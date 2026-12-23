use avian3d::prelude::{
    AngularVelocity, CollisionEventsEnabled, CollisionStart, Collisions, LinearVelocity,
    PhysicsSchedule, PhysicsStepSystems,
};
use bevy::ecs::system::SystemParam;
use bevy::prelude::{
    ChildOf, Commands, Entity, GlobalTransform, IntoScheduleConfigs, On, Plugin, Query, Res,
    ResMut, Resource, Time, Update, Vec3, With,
};
use std::collections::{HashMap, HashSet};

use super::construct::{Armor, ArmorParts, ArmorRoot};
use crate::exam::{ExamRuntime, ExamTarget, aim_vec_to_bevy};
use crate::robomaster::prelude::MarkerData;
use crate::robomaster::power_rune::prelude::Projectile;
use crate::statistic::ProjectileStatistics;

/// RM 2027 Rule Manual 5.1.1 / Table 5-1: small armor minimum normal impact velocity (m/s).
pub const RM2027_MIN_IMPACT_NORMAL_SPEED_MPS: f32 = 12.0;
/// RM 2027 Rule Manual 5.1.1 / Table 5-1: 17 mm minimum detection interval per armor plate (s).
pub const RM2027_MIN_DETECTION_INTERVAL_S: f64 = 0.050;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ArmorImpactOutcome {
    Accepted,
    RejectedLowNormalSpeed,
    RejectedCooldown,
}

/// Incoming speed component along the armor plate's inward normal (`-v_rel · n_out`).
#[inline]
pub fn normal_impact_speed(v_proj: Vec3, v_plate: Vec3, outward_normal: Vec3) -> f32 {
    let n = outward_normal.normalize_or_zero();
    -(v_proj - v_plate).dot(n)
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

#[derive(Resource, Default)]
struct ProjectilePreStepVelocities(HashMap<Entity, Vec3>);

#[derive(Resource, Default)]
struct ArmorHitCooldowns(HashMap<Entity, f64>);

#[derive(Resource, Default)]
struct ConsumedArmorProjectiles(HashSet<Entity>);

fn record_projectile_pre_step_velocities(
    mut cache: ResMut<ProjectilePreStepVelocities>,
    projectiles: Query<(Entity, &LinearVelocity), With<Projectile>>,
) {
    cache.0.clear();
    for (entity, vel) in &projectiles {
        cache.0.insert(entity, vel.0);
    }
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
    projectiles: Query<'w, 's, (Entity, &'static LinearVelocity), With<Projectile>>,
    armors: Query<'w, 's, (), With<Armor>>,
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

fn handle_armor_collision(
    event: On<CollisionStart>,
    mut commands: Commands,
    mut stats: ResMut<ProjectileStatistics>,
    mut cooldowns: ResMut<ArmorHitCooldowns>,
    mut consumed_projectiles: ResMut<ConsumedArmorProjectiles>,
    pre_step_vels: Res<ProjectilePreStepVelocities>,
    collisions: Collisions,
    time: Res<Time>,
    exam_runtime: Option<Res<ExamRuntime>>,
    q: ArmorCollisionQueries,
) {
    let projectile_body1 = event.body1.and_then(|body| q.projectiles.get(body).ok());
    let projectile_body2 = event.body2.and_then(|body| q.projectiles.get(body).ok());

    let (projectile_entity, proj_vel, projectile_collider, other_collider, other_body) =
        match (projectile_body1, projectile_body2) {
            (Some((e, v)), _) => (e, v, event.collider1, event.collider2, event.body2),
            (_, Some((e, v))) => (e, v, event.collider2, event.collider1, event.body1),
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

    let (outward_normal, contact_pos_world) = if let Some(res) =
        marker_plate_normal_and_center(plate_entity, other_body_pos, &q.armor_parts, &q.markers)
    {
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
                v_veh_bevy + omega_bevy.cross(contact_pos_world - body_global.translation())
            } else {
                let lin = lin_opt.map(|v| v.0).unwrap_or(Vec3::ZERO);
                let ang = ang_opt.map(|w| w.0).unwrap_or(Vec3::ZERO);
                lin + ang.cross(contact_pos_world - body_global.translation())
            }
        }
        _ => Vec3::ZERO,
    };

    let v_proj = pre_step_vels
        .0
        .get(&projectile_entity)
        .copied()
        .unwrap_or(proj_vel.0);
    let v_n = normal_impact_speed(v_proj, v_plate, outward_normal);
    let now_s = exam_runtime
        .as_deref()
        .filter(|rt| rt.started)
        .map(|rt| rt.sim_s)
        .unwrap_or_else(|| time.elapsed_secs_f64());

    match evaluate_armor_impact(v_n, now_s, cooldowns.0.get(&plate_entity).copied()) {
        ArmorImpactOutcome::Accepted => {
            cooldowns.0.insert(plate_entity, now_s);
            stats.increase_accurate();
        }
        ArmorImpactOutcome::RejectedLowNormalSpeed => {
            stats.increase_low_vn_rejected();
        }
        ArmorImpactOutcome::RejectedCooldown => {
            stats.increase_cooldown_rejected();
        }
    }
}

#[derive(Default)]
pub(super) struct ArmorCollisionPlugin;

impl Plugin for ArmorCollisionPlugin {
    fn build(&self, app: &mut bevy::app::App) {
        app.init_resource::<ProjectilePreStepVelocities>()
            .init_resource::<ArmorHitCooldowns>()
            .init_resource::<ConsumedArmorProjectiles>()
            .add_systems(
                PhysicsSchedule,
                record_projectile_pre_step_velocities.in_set(PhysicsStepSystems::First),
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
