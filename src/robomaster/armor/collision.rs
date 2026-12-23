use avian3d::prelude::{
    AngularVelocity, CollisionEventsEnabled, CollisionStart, Collisions, LinearVelocity,
    PhysicsSchedule, PhysicsStepSystems, Position,
};
use bevy::ecs::system::SystemParam;
use bevy::prelude::{
    ChildOf, Commands, Entity, GlobalTransform, IntoScheduleConfigs, On, Plugin, Query, Res,
    ResMut, Resource, Time, Update, Vec3, With,
};
use std::collections::{HashMap, HashSet};

use super::construct::{Armor, ArmorParts, ArmorRoot};
use crate::config::SimulationConfig;
use crate::exam::{ExamRuntime, ExamTarget, aim_vec_to_bevy};
use crate::robomaster::power_rune::prelude::Projectile;
use crate::robomaster::prelude::MarkerData;
use crate::statistic::ProjectileStatistics;
use crate::systems::ProjectileShotId;

/// RM 2027 Rule Manual 5.1.1 / Table 5-1: small armor minimum normal impact velocity (m/s).
pub const RM2027_MIN_IMPACT_NORMAL_SPEED_MPS: f32 = 12.0;
/// RM 2027 Rule Manual 5.1.1 / Table 5-1: 17 mm minimum detection interval per armor plate (s).
pub const RM2027_MIN_DETECTION_INTERVAL_S: f64 = 0.050;
/// RM 2027 small armor strike panel half-dimensions (135 x 125 mm).
pub const RM2027_STRIKE_HALF_WIDTH_M: f32 = 0.0675;
pub const RM2027_STRIKE_HALF_HEIGHT_M: f32 = 0.0625;
/// RM 2027 small armor lightbar core half-dimensions (135 x 56 mm).
pub const RM2027_CORE_HALF_WIDTH_M: f32 = 0.0675;
pub const RM2027_CORE_HALF_HEIGHT_M: f32 = 0.028;
/// RM 2027 Table 4-1 17 mm projectile radius (16.8 / 2 mm).
pub const RM2027_DEFAULT_PROJECTILE_RADIUS_M: f32 = 0.0084;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ArmorImpactOutcome {
    Accepted,
    RejectedLowNormalSpeed,
    RejectedCooldown,
}

#[derive(Debug, Copy, Clone)]
pub struct SubstepImpactGeom {
    pub t_hit_s: f64,
    pub v_n: f32,
    pub u_m: f32,
    pub v_m: f32,
    pub panel_x_m: f32,
    pub panel_y_m: f32,
    pub in_strike_panel: bool,
    pub core_hit_geom: bool,
}

/// Incoming speed component along the armor plate's inward normal (`-v_rel · n_out`).
#[inline]
pub fn normal_impact_speed(v_proj: Vec3, v_plate: Vec3, outward_normal: Vec3) -> f32 {
    let n = outward_normal.normalize_or_zero();
    -(v_proj - v_plate).dot(n)
}

/// Interpolate sub-step time-of-impact and RM 2027 plate-local hit coordinates.
#[allow(clippy::too_many_arguments)]
pub fn compute_substep_impact(
    pre_pos: Vec3,
    v_proj: Vec3,
    plate_center_end: Vec3,
    v_plate: Vec3,
    outward_normal: Vec3,
    projectile_radius_m: f32,
    step_end_s: f64,
    step_dt_s: f64,
) -> SubstepImpactGeom {
    let n = outward_normal.normalize_or_zero();
    let v_n = normal_impact_speed(v_proj, v_plate, n);
    let dt_f32 = step_dt_s as f32;
    let c_start = plate_center_end - v_plate * dt_f32;
    let d0 = (pre_pos - c_start).dot(n) - projectile_radius_m;
    let tau = if v_n > 1e-4 {
        (d0 / v_n).clamp(0.0, dt_f32)
    } else {
        dt_f32
    };
    let t_hit_s = (step_end_s - step_dt_s) + (tau as f64);
    let p_surface = pre_pos + v_proj * tau - n * projectile_radius_m;
    let c_hit = c_start + v_plate * tau;
    let rel = p_surface - c_hit;
    let mut u_axis = Vec3::Y.cross(n).normalize_or_zero();
    if u_axis == Vec3::ZERO {
        u_axis = Vec3::X;
    }
    let v_axis = n.cross(u_axis).normalize_or_zero();
    let u_m = rel.dot(u_axis);
    let v_m = rel.dot(v_axis);
    let panel_x_m = u_m + RM2027_STRIKE_HALF_WIDTH_M;
    let panel_y_m = v_m + RM2027_STRIKE_HALF_HEIGHT_M;
    let in_strike_panel =
        u_m.abs() <= RM2027_STRIKE_HALF_WIDTH_M && v_m.abs() <= RM2027_STRIKE_HALF_HEIGHT_M;
    let core_hit_geom =
        u_m.abs() <= RM2027_CORE_HALF_WIDTH_M && v_m.abs() <= RM2027_CORE_HALF_HEIGHT_M;
    SubstepImpactGeom {
        t_hit_s,
        v_n,
        u_m,
        v_m,
        panel_x_m,
        panel_y_m,
        in_strike_panel,
        core_hit_geom,
    }
}

/// Recover sub-step ToI across Avian `SweptCcd`'s 1-tick deferred `CollisionStart`:
/// when the ball is already clamped at the surface at tick start (`d0_curr <= 1e-4`),
/// compute ToI from the previous tick `[step_end_s - 2*dt, step_end_s - dt]` if available.
#[allow(clippy::too_many_arguments)]
fn compute_substep_impact_with_history(
    prev: Option<ProjectilePreStep>,
    curr: ProjectilePreStep,
    plate_center_end: Vec3,
    v_plate: Vec3,
    outward_normal: Vec3,
    projectile_radius_m: f32,
    step_end_s: f64,
    step_dt_s: f64,
) -> SubstepImpactGeom {
    let n = outward_normal.normalize_or_zero();
    let dt_f32 = step_dt_s as f32;
    let c_start_curr = plate_center_end - v_plate * dt_f32;
    let d0_curr = (curr.pos - c_start_curr).dot(n) - projectile_radius_m;
    if d0_curr <= 1e-4
        && let Some(prev_st) = prev
    {
        let c_end_prev = c_start_curr;
        let c_start_prev = c_end_prev - v_plate * dt_f32;
        let d0_prev = (prev_st.pos - c_start_prev).dot(n) - projectile_radius_m;
        if d0_prev > 1e-4 {
            return compute_substep_impact(
                prev_st.pos,
                prev_st.vel,
                c_end_prev,
                v_plate,
                outward_normal,
                projectile_radius_m,
                step_end_s - step_dt_s,
                step_dt_s,
            );
        }
    }
    compute_substep_impact(
        curr.pos,
        curr.vel,
        plate_center_end,
        v_plate,
        outward_normal,
        projectile_radius_m,
        step_end_s,
        step_dt_s,
    )
}

/// Evaluate RM 2027 armor trigger validity from normal impact speed and per-plate cooldown.
#[inline]
pub fn evaluate_armor_impact(
    v_n: f32,
    now_s: f64,
    last_hit_s: Option<f64>,
) -> ArmorImpactOutcome {
    if v_n <= RM2027_MIN_IMPACT_NORMAL_SPEED_MPS {
        return ArmorImpactOutcome::RejectedLowNormalSpeed;
    }
    if let Some(last) = last_hit_s
        && now_s - last < RM2027_MIN_DETECTION_INTERVAL_S - 1e-6
    {
        return ArmorImpactOutcome::RejectedCooldown;
    }
    ArmorImpactOutcome::Accepted
}

#[derive(Copy, Clone, Debug)]
struct ProjectilePreStep {
    pos: Vec3,
    vel: Vec3,
}

#[derive(Copy, Clone, Debug)]
struct ProjectileHistory {
    prev: Option<ProjectilePreStep>,
    curr: ProjectilePreStep,
}

#[derive(Resource, Default)]
struct ProjectilePreStepStates(HashMap<Entity, ProjectileHistory>);

#[derive(Resource, Default)]
struct PhysicsStepClock {
    step_end_s: f64,
    step_dt_s: f64,
}

#[derive(Resource, Default)]
struct ArmorHitCooldowns(HashMap<Entity, f64>);

#[derive(Resource, Default)]
struct ConsumedArmorProjectiles(HashSet<Entity>);

fn record_projectile_pre_step_state(
    mut cache: ResMut<ProjectilePreStepStates>,
    mut step_clock: ResMut<PhysicsStepClock>,
    time: Res<Time>,
    exam_runtime: Option<Res<ExamRuntime>>,
    projectiles: Query<(Entity, &Position, &LinearVelocity), With<Projectile>>,
) {
    step_clock.step_dt_s = time.delta_secs_f64();
    step_clock.step_end_s = exam_runtime
        .as_deref()
        .filter(|rt| rt.started)
        .map(|rt| rt.sim_s)
        .unwrap_or_else(|| time.elapsed_secs_f64());

    let mut next = HashMap::with_capacity(cache.0.len());
    for (entity, pos, vel) in &projectiles {
        let prev = cache.0.get(&entity).map(|h| h.curr);
        next.insert(
            entity,
            ProjectileHistory {
                prev,
                curr: ProjectilePreStep {
                    pos: pos.0,
                    vel: vel.0,
                },
            },
        );
    }
    cache.0 = next;
}

fn cleanup_consumed_armor_projectiles(
    mut consumed: ResMut<ConsumedArmorProjectiles>,
    projectiles: Query<(), With<Projectile>>,
) {
    consumed.0.retain(|entity| projectiles.contains(*entity));
}

fn find_armor_root(
    entity: Entity,
    armor_roots: &Query<(), With<ArmorRoot>>,
    child_of: &Query<&ChildOf>,
) -> Entity {
    if armor_roots.contains(entity) {
        return entity;
    }
    child_of
        .iter_ancestors(entity)
        .find(|ancestor| armor_roots.contains(*ancestor))
        .unwrap_or(entity)
}

fn marker_plate_normal_and_center(
    plate_entity: Entity,
    other_body_pos: Option<Vec3>,
    armor_parts: &Query<&ArmorParts>,
    markers: &Query<(&MarkerData, &GlobalTransform)>,
) -> Option<(Vec3, Vec3)> {
    let parts = armor_parts.get(plate_entity).ok()?;
    let (marker_data, marker_global) = markers.get(parts.marker()).ok()?;
    let pts = marker_data.0.map(|v| marker_global.transform_point(v));
    let center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    let mut normal = (pts[1] - pts[0]).cross(pts[2] - pts[0]);
    if normal.length_squared() < 1e-10 {
        normal = (pts[2] - pts[0]).cross(pts[3] - pts[0]);
    }
    let mut normal = normal.normalize_or_zero();
    if normal == Vec3::ZERO {
        return None;
    }
    if let Some(body_pos) = other_body_pos {
        let radial_xz = Vec3::new(center.x - body_pos.x, 0.0, center.z - body_pos.z);
        if normal.dot(radial_xz) < 0.0 {
            normal = -normal;
        }
    }
    Some((normal, center))
}

#[derive(SystemParam)]
struct ArmorCollisionQueries<'w, 's> {
    projectiles: Query<
        'w,
        's,
        (
            Entity,
            &'static LinearVelocity,
            Option<&'static ProjectileShotId>,
        ),
        With<Projectile>,
    >,
    armors: Query<'w, 's, &'static Armor>,
    armor_roots: Query<'w, 's, (), With<ArmorRoot>>,
    armor_parts: Query<'w, 's, &'static ArmorParts>,
    markers: Query<'w, 's, (&'static MarkerData, &'static GlobalTransform)>,
    exam_targets: Query<'w, 's, (), With<ExamTarget>>,
    bodies: Query<
        'w,
        's,
        (
            &'static GlobalTransform,
            Option<&'static LinearVelocity>,
            Option<&'static AngularVelocity>,
        ),
    >,
    globals: Query<'w, 's, &'static GlobalTransform>,
    child_of: Query<'w, 's, &'static ChildOf>,
}

#[allow(clippy::too_many_arguments)]
fn handle_armor_collision(
    event: On<CollisionStart>,
    mut commands: Commands,
    mut stats: ResMut<ProjectileStatistics>,
    mut cooldowns: ResMut<ArmorHitCooldowns>,
    mut consumed_projectiles: ResMut<ConsumedArmorProjectiles>,
    pre_step_states: Res<ProjectilePreStepStates>,
    step_clock: Res<PhysicsStepClock>,
    collisions: Collisions,
    time: Res<Time>,
    sim_config: Option<Res<SimulationConfig>>,
    mut exam_runtime: Option<ResMut<ExamRuntime>>,
    q: ArmorCollisionQueries,
) {
    let projectile_body1 = event.body1.and_then(|body| q.projectiles.get(body).ok());
    let projectile_body2 = event.body2.and_then(|body| q.projectiles.get(body).ok());

    let (projectile_entity, proj_vel, shot_id, projectile_collider, other_collider, other_body) =
        match (projectile_body1, projectile_body2) {
            (Some((e, v, sid)), _) => (e, v, sid, event.collider1, event.collider2, event.body2),
            (_, Some((e, v, sid))) => (e, v, sid, event.collider2, event.collider1, event.body1),
            _ => return,
        };

    let is_armor = q.armors.contains(other_collider)
        || q.child_of
            .iter_ancestors(other_collider)
            .any(|ancestor| q.armors.contains(ancestor));
    if !is_armor {
        return;
    }

    if !consumed_projectiles.0.insert(projectile_entity) {
        return;
    }
    // Disable collision events for this projectile so it only evaluates once.
    commands
        .entity(projectile_entity)
        .remove::<CollisionEventsEnabled>();

    let plate_entity = find_armor_root(other_collider, &q.armor_roots, &q.child_of);
    let other_body_data = other_body.and_then(|body| q.bodies.get(body).ok());
    let other_body_pos = other_body_data.map(|(tf, _, _)| tf.translation());

    let marker_res =
        marker_plate_normal_and_center(plate_entity, other_body_pos, &q.armor_parts, &q.markers);
    let has_marker_plane = marker_res.is_some();
    let (outward_normal, plate_center_end) = if let Some(res) = marker_res {
        res
    } else {
        let fallback_normal = collisions
            .get(event.collider1, event.collider2)
            .and_then(|pair| {
                pair.manifolds.first().map(|m| {
                    // ContactManifold.normal points from pair.collider1 to pair.collider2.
                    if pair.collider1 == projectile_collider {
                        -m.normal
                    } else {
                        m.normal
                    }
                })
            })
            .unwrap_or(Vec3::ZERO);
        let fallback_pos = q
            .globals
            .get(other_collider)
            .or_else(|_| q.globals.get(projectile_entity))
            .map(|tf| tf.translation())
            .unwrap_or(Vec3::ZERO);
        (fallback_normal, fallback_pos)
    };

    let v_plate = match (other_body, other_body_data) {
        (Some(body), Some((body_global, lin_opt, ang_opt))) => {
            if q.exam_targets.contains(body)
                && let Some(rt) = exam_runtime.as_deref()
            {
                let v_veh_bevy = aim_vec_to_bevy(rt.current_vel_aim);
                let omega_bevy = Vec3::new(0.0, rt.current_omega_z as f32, 0.0);
                v_veh_bevy + omega_bevy.cross(plate_center_end - body_global.translation())
            } else {
                let lin = lin_opt.map(|v| v.0).unwrap_or(Vec3::ZERO);
                let ang = ang_opt.map(|w| w.0).unwrap_or(Vec3::ZERO);
                lin + ang.cross(plate_center_end - body_global.translation())
            }
        }
        _ => Vec3::ZERO,
    };

    let (prev_state, curr_state) = match pre_step_states.0.get(&projectile_entity) {
        Some(hist) => (hist.prev, hist.curr),
        None => (
            None,
            ProjectilePreStep {
                pos: q
                    .globals
                    .get(projectile_entity)
                    .map(|tf| tf.translation())
                    .unwrap_or(plate_center_end),
                vel: proj_vel.0,
            },
        ),
    };
    let radius_m = sim_config
        .as_deref()
        .map(|c| c.projectile.diameter * 0.5)
        .unwrap_or(RM2027_DEFAULT_PROJECTILE_RADIUS_M);
    let step_end_s = if step_clock.step_dt_s > 0.0 {
        step_clock.step_end_s
    } else {
        exam_runtime
            .as_deref()
            .filter(|rt| rt.started)
            .map(|rt| rt.sim_s)
            .unwrap_or_else(|| time.elapsed_secs_f64())
    };
    let step_dt_s = if step_clock.step_dt_s > 0.0 {
        step_clock.step_dt_s
    } else {
        time.delta_secs_f64()
    };
    let geom = compute_substep_impact_with_history(
        prev_state,
        curr_state,
        plate_center_end,
        v_plate,
        outward_normal,
        radius_m,
        step_end_s,
        step_dt_s,
    );

    if has_marker_plane && (!geom.in_strike_panel || geom.v_n <= 0.0) {
        if let (Some(rt), Some(sid)) = (exam_runtime.as_deref_mut(), shot_id) {
            let plate_name = q
                .armors
                .get(plate_entity)
                .or_else(|_| q.armors.get(other_collider))
                .map(|a| a.name.as_str())
                .unwrap_or("unknown");
            let t_hit_us = 1_000 + (geom.t_hit_s * 1e6).round().max(0.0) as u64;
            rt.log_impact_event(
                sid.0,
                plate_name,
                false,
                false,
                "outside_panel",
                t_hit_us,
                geom.v_n,
                geom.u_m,
                geom.v_m,
                geom.panel_x_m,
                geom.panel_y_m,
            );
        }
        return;
    }

    let outcome = evaluate_armor_impact(
        geom.v_n,
        geom.t_hit_s,
        cooldowns.0.get(&plate_entity).copied(),
    );
    let (hit, outcome_str) = match outcome {
        ArmorImpactOutcome::Accepted => {
            cooldowns.0.insert(plate_entity, geom.t_hit_s);
            stats.increase_accurate();
            (true, "accepted")
        }
        ArmorImpactOutcome::RejectedLowNormalSpeed => {
            stats.increase_low_vn_rejected();
            (false, "low_vn")
        }
        ArmorImpactOutcome::RejectedCooldown => {
            stats.increase_cooldown_rejected();
            (false, "cooldown")
        }
    };

    if let (Some(rt), Some(sid)) = (exam_runtime.as_deref_mut(), shot_id) {
        let plate_name = q
            .armors
            .get(plate_entity)
            .or_else(|_| q.armors.get(other_collider))
            .map(|a| a.name.as_str())
            .unwrap_or("unknown");
        let t_hit_us = 1_000 + (geom.t_hit_s * 1e6).round().max(0.0) as u64;
        rt.log_impact_event(
            sid.0,
            plate_name,
            hit,
            hit && geom.core_hit_geom,
            outcome_str,
            t_hit_us,
            geom.v_n,
            geom.u_m,
            geom.v_m,
            geom.panel_x_m,
            geom.panel_y_m,
        );
    }
}

#[derive(Default)]
pub(super) struct ArmorCollisionPlugin;

impl Plugin for ArmorCollisionPlugin {
    fn build(&self, app: &mut bevy::app::App) {
        app.init_resource::<ProjectilePreStepStates>()
            .init_resource::<PhysicsStepClock>()
            .init_resource::<ArmorHitCooldowns>()
            .init_resource::<ConsumedArmorProjectiles>()
            .add_systems(
                PhysicsSchedule,
                record_projectile_pre_step_state
                    .in_set(PhysicsStepSystems::First)
                    .ambiguous_with(PhysicsStepSystems::First),
            )
            .add_systems(Update, cleanup_consumed_armor_projectiles)
            .add_observer(handle_armor_collision);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robomaster::armor::common::{ArmorLabel, ArmorSpec, SmallArmorLabel};
    use crate::robomaster::common::Team;
    use avian3d::prelude::*;
    use bevy::{prelude::*, time::TimeUpdateStrategy};
    use std::time::Duration;

    fn test_armor() -> Armor {
        Armor {
            name: "1_ARMOR".to_string(),
            team: Team::Red,
            spec: ArmorSpec::Small(SmallArmorLabel::Three),
            label: ArmorLabel::Three,
        }
    }

    fn make_test_app() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            PhysicsPlugins::new(Update),
            ArmorCollisionPlugin,
        ))
        .init_resource::<ProjectileStatistics>()
        .insert_resource(Gravity(Vec3::ZERO))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 120.0,
        )));
        app.finish();
        app.cleanup();
        app
    }

    fn spawn_shot(app: &mut App, pos: Vec3, vel: Vec3) -> Entity {
        app.world_mut()
            .spawn((
                Projectile,
                RigidBody::Dynamic,
                Collider::sphere(0.0084),
                Mass(0.0032),
                Restitution::new(0.3),
                Transform::from_translation(pos),
                LinearVelocity(vel),
            ))
            .id()
    }

    #[test]
    fn substep_toi_resolves_50ms_across_tick_boundaries() {
        let dt = 0.004_f64;
        // Plate faces +Z at z=0. Projectile radius=0.0084 starts at z=0.0524, v_z=-22.0.
        // Surface distance d0 = 0.044 m -> tau = 2.0 ms inside [1.000, 1.004].
        let g = compute_substep_impact(
            Vec3::new(0.0, 0.045, 0.0524),
            Vec3::new(0.0, 0.0, -22.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::Z,
            0.0084,
            1.004,
            dt,
        );
        assert!((g.t_hit_s - 1.002).abs() < 1e-5, "t_hit_s={}", g.t_hit_s);
        assert!((g.v_n - 22.0).abs() < 1e-4);
        assert!((g.panel_x_m - 0.0675).abs() < 1e-4);
        assert!((g.panel_y_m - (0.0625 + 0.045)).abs() < 1e-4);
        assert!(!g.core_hit_geom);

        // 50.5 ms real spacing spanning 4 ms discrete ticks -> accepted; 47.5 ms -> rejected.
        assert_eq!(
            evaluate_armor_impact(22.0, 1.0525, Some(1.0020)),
            ArmorImpactOutcome::Accepted
        );
        assert_eq!(
            evaluate_armor_impact(22.0, 1.0495, Some(1.0020)),
            ArmorImpactOutcome::RejectedCooldown
        );
    }

    #[test]
    fn swept_ccd_1tick_delay_recovers_exact_prev_tick_toi() {
        let dt = 0.004_f64;
        // Tick [3.381, 3.385]: ball is already clamped onto the front face (d0_curr = 0.0).
        // Tick [3.377, 3.381]: ball started 0.053 m before the face moving at 22 m/s -> tau = 2.409 ms -> t_hit = 3.379409 s.
        let prev = ProjectilePreStep {
            pos: Vec3::new(0.0, 0.0, 0.0084 + 0.053),
            vel: Vec3::new(0.0, 0.0, -22.0),
        };
        let curr = ProjectilePreStep {
            pos: Vec3::new(0.0, 0.0, 0.0084),
            vel: Vec3::new(0.0, 0.0, -22.0),
        };
        let g = compute_substep_impact_with_history(
            Some(prev),
            curr,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::Z,
            0.0084,
            3.385,
            dt,
        );
        assert!(
            (g.t_hit_s - 3.379409).abs() < 1e-4,
            "expected ~3.379409s, got {}",
            g.t_hit_s
        );
    }

    #[test]
    fn outside_panel_flagged_when_u_exceeds_67_5mm() {
        let g_out = compute_substep_impact(
            Vec3::new(0.080, 0.0, 0.0524),
            Vec3::new(0.0, 0.0, -22.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::Z,
            0.0084,
            1.004,
            0.004,
        );
        assert!(!g_out.in_strike_panel);

        let g_panel_only = compute_substep_impact(
            Vec3::new(0.060, 0.050, 0.0524),
            Vec3::new(0.0, 0.0, -22.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::Z,
            0.0084,
            1.004,
            0.004,
        );
        assert!(g_panel_only.in_strike_panel);
        assert!(!g_panel_only.core_hit_geom);
    }

    #[test]
    fn rm2027_normal_speed_and_cooldown_rules() {
        let n = Vec3::NEG_X;
        let vn_head_on = normal_impact_speed(Vec3::new(22.0, 0.0, 0.0), Vec3::ZERO, n);
        assert!((vn_head_on - 22.0).abs() < 1e-4);
        assert_eq!(
            evaluate_armor_impact(vn_head_on, 1.0, None),
            ArmorImpactOutcome::Accepted
        );

        let vn_slow = normal_impact_speed(Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO, n);
        assert_eq!(
            evaluate_armor_impact(vn_slow, 1.0, None),
            ArmorImpactOutcome::RejectedLowNormalSpeed
        );

        let angle = 60.0_f32.to_radians();
        let vn_oblique = normal_impact_speed(
            Vec3::new(22.0 * angle.cos(), 0.0, 22.0 * angle.sin()),
            Vec3::ZERO,
            n,
        );
        assert!((vn_oblique - 11.0).abs() < 1e-3);
        assert_eq!(
            evaluate_armor_impact(vn_oblique, 1.0, None),
            ArmorImpactOutcome::RejectedLowNormalSpeed
        );

        let vn_back = normal_impact_speed(Vec3::new(-22.0, 0.0, 0.0), Vec3::ZERO, n);
        assert_eq!(
            evaluate_armor_impact(vn_back, 1.0, None),
            ArmorImpactOutcome::RejectedLowNormalSpeed
        );

        assert_eq!(
            evaluate_armor_impact(22.0, 1.030, Some(1.000)),
            ArmorImpactOutcome::RejectedCooldown
        );
        assert_eq!(
            evaluate_armor_impact(22.0, 1.050, Some(1.000)),
            ArmorImpactOutcome::Accepted
        );
    }

    #[test]
    fn avian_collision_start_enforces_vn_and_50ms_cooldown() {
        let mut app = make_test_app();
        app.world_mut().spawn((
            test_armor(),
            RigidBody::Static,
            Collider::cuboid(0.02, 2.0, 2.0),
            Transform::IDENTITY,
        ));

        // 1. 22 m/s head-on -> accepted
        let p1 = spawn_shot(&mut app, Vec3::new(-0.10, 0.0, 0.0), Vec3::new(22.0, 0.0, 0.0));
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p1);
        let stats = app.world().resource::<ProjectileStatistics>();
        assert_eq!(stats.accurate_count, 1);
        assert_eq!(stats.low_vn_rejected_count, 0);
        assert_eq!(stats.cooldown_rejected_count, 0);

        // Wait >= 60 ms (8 ticks @ 120 Hz = 66.7 ms) so cooldown resets.
        for _ in 0..8 {
            app.update();
        }

        // 2. 10 m/s head-on -> rejected low vn
        let p2 = spawn_shot(&mut app, Vec3::new(-0.05, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0));
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p2);
        let stats = app.world().resource::<ProjectileStatistics>();
        assert_eq!(stats.accurate_count, 1);
        assert_eq!(stats.low_vn_rejected_count, 1);

        // 3. 22 m/s at 65 deg oblique (v_n ~= 9.3 m/s) -> rejected low vn
        let oblique = 65.0_f32.to_radians();
        let p3 = spawn_shot(
            &mut app,
            Vec3::new(-0.05, 0.0, 0.0),
            Vec3::new(22.0 * oblique.cos(), 0.0, 22.0 * oblique.sin()),
        );
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p3);
        let stats = app.world().resource::<ProjectileStatistics>();
        assert_eq!(stats.accurate_count, 1);
        assert_eq!(stats.low_vn_rejected_count, 2);

        // 4. Two 22 m/s head-on shots spaced ~25 ms apart -> first accepted, second cooldown-rejected.
        let p4 = spawn_shot(&mut app, Vec3::new(-0.10, 0.0, 0.0), Vec3::new(22.0, 0.0, 0.0));
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p4);
        let p5 = spawn_shot(&mut app, Vec3::new(-0.08, 0.0, 0.0), Vec3::new(22.0, 0.0, 0.0));
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p5);
        let stats = app.world().resource::<ProjectileStatistics>();
        assert_eq!(stats.accurate_count, 2);
        assert_eq!(stats.cooldown_rejected_count, 1);

        // 5. Wait >= 60 ms more -> third head-on accepted.
        for _ in 0..8 {
            app.update();
        }
        let p6 = spawn_shot(&mut app, Vec3::new(-0.10, 0.0, 0.0), Vec3::new(22.0, 0.0, 0.0));
        for _ in 0..3 {
            app.update();
        }
        app.world_mut().despawn(p6);
        let stats = app.world().resource::<ProjectileStatistics>();
        assert_eq!(stats.accurate_count, 3);
        assert_eq!(stats.low_vn_rejected_count, 2);
        assert_eq!(stats.cooldown_rejected_count, 1);
    }
}
