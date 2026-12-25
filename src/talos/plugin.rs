use crate::capture::driver::{CaptureConfig, CapturedFrameKind};
use crate::capture::{IMAGE_HEIGHT, IMAGE_WIDTH};
use crate::components::{
    Controlled, InfantryChassis, InfantryGimbal, InfantryLaunchOffset, SubscribeAutoAim,
};
use crate::config::SimulationConfig;
use crate::systems::{FixedSimSystems, GimbalAimTarget, GimbalAimTracker, projectile_launch};
use crate::talos::capture::{
    TalosCaptureContext, TalosCapturePlugin, TalosFrameStamp, TalosTimingTracker,
    advance_talos_frame_stamp, publish_talos_runtime_state_system,
};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use talos_ipc::*;

#[derive(Resource)]
pub struct ShmSubscriberRes(pub Arc<Mutex<ShmSubscriber>>);

#[derive(Resource, Deref, DerefMut)]
pub struct TalosEnabled(pub AtomicBool);

pub struct TalosPluginConfig {
    pub width: u32,
    pub height: u32,
    pub fov_y: f32,
    pub texture_format: TextureFormat,
}

impl Default for TalosPluginConfig {
    fn default() -> Self {
        let config = SimulationConfig::default();
        Self {
            width: IMAGE_WIDTH,
            height: IMAGE_HEIGHT,
            fov_y: config.camera.fov.to_radians(),
            texture_format: TextureFormat::Rgba8UnormSrgb,
        }
    }
}

fn should_publish_ground_truth() -> bool {
    let hide = std::env::var("DAEDALUS_HIDE_GROUND_TRUTH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let exam = std::env::var("DAEDALUS_EXAM_SCENARIO")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    !hide && !exam
}

#[derive(Default)]
pub struct TalosPlugin {
    pub config: TalosPluginConfig,
}

impl Plugin for TalosPlugin {
    fn build(&self, app: &mut App) {
        let publisher = match ShmPublisher::create() {
            Ok(p) => {
                info!("talos shm created");
                p
            }
            Err(e) => {
                error!("cannot create talos shm: {}", e);
                return;
            }
        };

        let publisher = Arc::new(Mutex::new(publisher));

        let capture_config = CaptureConfig {
            width: self.config.width,
            height: self.config.height,
            texture_format: self.config.texture_format,
            frame_kind: CapturedFrameKind::Rgb8,
        };

        let timing = TalosTimingTracker::new();
        let capture_context = TalosCaptureContext {
            publisher: publisher.clone(),
            fov_y: self.config.fov_y,
            timing: timing.clone(),
        };

        app.init_resource::<TalosFrameStamp>();
        app.insert_resource(timing);

        app.add_plugins(TalosCapturePlugin {
            config: capture_config,
            context: capture_context,
        });

        match ShmSubscriber::connect() {
            Ok(subscriber) => {
                info!("connected to talos-cpp");
                app.insert_resource(ShmSubscriberRes(Arc::new(Mutex::new(subscriber))));
            }
            Err(_) => {
                info!("could not connect to talos-cpp");
            }
        }

        app.insert_resource(TalosEnabled(AtomicBool::new(true)));
        app.add_systems(Last, (advance_talos_frame_stamp, heartbeat_system));
        app.add_systems(
            Last,
            publish_talos_runtime_state_system.after(advance_talos_frame_stamp),
        );
        if should_publish_ground_truth() {
            app.add_systems(
                Last,
                crate::talos::ground_truth::publish_ground_truth_system
                    .after(publish_talos_runtime_state_system),
            );
        } else {
            info!("talos ground_truth publishing disabled (exam/anti-cheat mode)");
        }
        app.add_systems(
            FixedPostUpdate,
            publish_talos_runtime_state_system
                .after(crate::exam::exam_launcher_step)
                .run_if(resource_exists::<crate::exam::ExamLauncher>),
        );
        app.add_systems(
            FixedUpdate,
            process_subscription
                .in_set(FixedSimSystems::ConsumeCommands)
                .run_if(|enabled: Res<SubscribeAutoAim>| enabled.load(Ordering::Acquire)),
        );
    }
}

fn process_subscription(
    context: Option<Res<ShmSubscriberRes>>,
    mut exam_runtime: Option<ResMut<crate::exam::ExamRuntime>>,
    mut exam_launcher: Option<ResMut<crate::exam::ExamLauncher>>,
    timing: Option<Res<TalosTimingTracker>>,
    mut commands: Commands,
    gimbal: Single<
        (Entity, Option<&mut GimbalAimTracker>),
        (
            With<Controlled>,
            With<InfantryGimbal>,
            Without<InfantryChassis>,
            Without<InfantryLaunchOffset>,
        ),
    >,
) {
    let Some(ctx) = context else {
        return;
    };
    let (gimbal_entity, tracker) = gimbal.into_inner();

    let Some(cmd) = recv_gimbal_cmd(&ctx) else {
        return;
    };
    let all_finite = cmd.yaw_deg.is_finite()
        && cmd.pitch_deg.is_finite()
        && cmd.distance_m.is_finite()
        && cmd.yaw_vel_radps.is_finite()
        && cmd.pitch_vel_radps.is_finite();
    if let Some(rt) = exam_runtime.as_deref_mut() {
        let (pub_seq, pub_us, now_us) = timing
            .as_deref()
            .map(|t| {
                let (seq, us) = t.latest_published();
                (seq, us, t.elapsed_us())
            })
            .unwrap_or((0, 0, 0));
        rt.record_gimbal_cmd(all_finite, pub_seq, pub_us, now_us);
    }
    if !all_finite {
        if let Some(launcher) = exam_launcher.as_deref_mut() {
            launcher.set_fire_intent(false);
        }
        return;
    }
    // No solution from the solver: drop the target so the PID loop stops driving.
    if cmd.distance_m == -1.0 {
        if let Some(launcher) = exam_launcher.as_deref_mut() {
            launcher.set_fire_intent(false);
        }
        commands.entity(gimbal_entity).remove::<GimbalAimTracker>();
        return;
    }
    if let Some(launcher) = exam_launcher.as_deref_mut() {
        launcher.set_fire_intent(cmd.fire_advice == 1);
    } else if cmd.fire_advice == 1 {
        commands.queue(|w: &mut World| {
            w.run_system_once(projectile_launch).unwrap();
        });
    }

    let yaw_vel = if cmd.yaw_vel_radps.is_finite() {
        cmd.yaw_vel_radps
    } else {
        0.0
    };
    // host/target_euler pit_dot is FLU nose-down positive; Bevy GimbalAimTarget pitch is nose-up positive.
    let pitch_vel = if cmd.pitch_vel_radps.is_finite() {
        -cmd.pitch_vel_radps
    } else {
        0.0
    };
    let target = GimbalAimTarget::from_solver_degrees(cmd.yaw_deg, -cmd.pitch_deg)
        .with_velocity_radps(yaw_vel, pitch_vel);
    match tracker {
        Some(mut tracker) => tracker.retarget(target),
        None => {
            commands
                .entity(gimbal_entity)
                .insert(GimbalAimTracker::new(target));
        }
    }
}

fn heartbeat_system(context: Option<Res<TalosCaptureContext>>) {
    if let Some(ctx) = context {
        if let Ok(mut publisher) = ctx.publisher.lock() {
            publisher.update_heartbeat();
        }
    }
}

pub fn publish_pose(
    context: &TalosCaptureContext,
    index: PoseIndex,
    position: [f32; 3],
    quaternion: [f32; 4],
    frame_seq: u64,
    timestamp_ns: u64,
) {
    if let Ok(mut publisher) = context.publisher.lock() {
        publisher.publish_pose(index, position, quaternion, frame_seq, timestamp_ns);
    }
}

pub fn recv_gimbal_cmd(subscriber: &ShmSubscriberRes) -> Option<GimbalCmd> {
    subscriber.0.lock().ok()?.recv_gimbal_cmd()
}

pub const M_ALIGN_MAT3: Mat3 = Mat3::from_cols(
    Vec3::new(0.0, -1.0, 0.0), // M[0,0], M[1,0], M[2,0]
    Vec3::new(0.0, 0.0, 1.0),  // M[0,1], M[1,1], M[2,1]
    Vec3::new(-1.0, 0.0, 0.0), // M[0,2], M[1,2], M[2,2]
);

#[inline]
pub fn to_ros(bevy_transform: Transform) -> Transform {
    let new_rotation = to_ros_quat(bevy_transform.rotation);
    let new_translation = to_ros_translation(bevy_transform.translation);
    Transform::from_translation(new_translation).with_rotation(new_rotation)
}

pub fn to_ros_translation(vec3: Vec3) -> Vec3 {
    let align_rot_mat = M_ALIGN_MAT3;
    let new_translation = align_rot_mat * vec3;
    new_translation
}

pub fn to_ros_quat(quat: Quat) -> Quat {
    let align_rot_mat = M_ALIGN_MAT3;
    let align_quat = Quat::from_mat3(&align_rot_mat);
    let new_rotation = align_quat * quat * align_quat.inverse();
    new_rotation
}
