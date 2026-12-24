use crate::capture::{CaptureSource, IMAGE_HEIGHT, IMAGE_WIDTH, compute_camera_intrinsics};
use crate::components::{
    CameraMode, Controlled, FollowingType, Infantry, InfantryGimbal, InfantryLaunchOffset,
};
use crate::config::SimulationConfig;
use crate::robomaster::prelude::{
    Armor, ArmorParts, MarkerData, RM2027_MIN_DETECTION_INTERVAL_S,
    RM2027_MIN_IMPACT_NORMAL_SPEED_MPS,
};
use crate::statistic::ProjectileStatistics;
use crate::systems::{FixedSimSystems, spawn_17mm_projectile};
use crate::talos::capture::advance_talos_frame_stamp;
use avian3d::prelude::{AngularVelocity, LinearVelocity, PhysicsSystems};
use bevy::app::AppExit;
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Player camera pivot height in Bevy world (floor median ~0.064 m + 0.40 m).
pub const EXAM_PLAYER_CAM_Y_BEVY: f32 = 0.464;
/// Target root height in Bevy world (floor median ~0.064 m + 0.2313 m chassis clearance).
pub const EXAM_TARGET_ROOT_Y_BEVY: f32 = 0.2955;

/// Canonical rotation from Bevy world (X right, Y up, -Z forward) to W_aim (X right, Y forward, Z up).
/// Equivalent to Rx(+90 deg), with det = +1, and equals M_ROS_TO_BODY * M_ALIGN_MAT3.
pub const M_BEVY_TO_AIM: Mat3 = Mat3::from_cols(Vec3::X, Vec3::Z, Vec3::NEG_Y);

pub const TRUTH_HEADER: &str = concat!(
    "sim_time_us\t",
    "cam_x\tcam_y\tcam_z\t",
    "cam_r00\tcam_r01\tcam_r02\tcam_r10\tcam_r11\tcam_r12\tcam_r20\tcam_r21\tcam_r22\t",
    "veh_x\tveh_y\tveh_z\t",
    "veh_r00\tveh_r01\tveh_r02\tveh_r10\tveh_r11\tveh_r12\tveh_r20\tveh_r21\tveh_r22\t",
    "vel_x\tvel_y\tvel_z\tomega_z\n"
);

#[inline]
pub fn bevy_vec_to_aim(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

#[inline]
pub fn aim_vec_to_bevy(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

#[inline]
pub fn bevy_rot_to_aim_mat3(q: Quat) -> Mat3 {
    M_BEVY_TO_AIM * Mat3::from_quat(q) * M_BEVY_TO_AIM.transpose()
}

/// Serialize a Mat3 in row-major order (Bevy's `to_cols_array` is column-major).
#[inline]
pub fn mat3_row_major(m: Mat3) -> [f32; 9] {
    let r0 = m.row(0);
    let r1 = m.row(1);
    let r2 = m.row(2);
    [r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z]
}

#[derive(Component)]
pub struct ExamTarget;

/// Placed on the local robot's `VEHICLE` visual root so first-person camera can hide it
/// cleanly via `Visibility::Hidden` without clobbering child armor/sticker visibilities.
#[derive(Component)]
pub struct ControlledVisualRoot;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ExamScenario {
    pub id: String,
    pub mode: String,
    pub duration_s: f64,
    pub base_distance_m: f64,
    pub origin_offset_xyz: [f64; 3],
    pub phase_offset_s: f64,
    pub initial_spin_rad: f64,
    pub spin_dir: f64,
    pub x_scale: f64,
    pub y_scale: f64,
    pub x_limit_m: f64,
    pub y_limit_m: f64,
    pub max_distance_m: Option<f64>,
    pub static_duration_s: f64,
    pub ramp_duration_s: f64,
    pub s1_x_amp_m: f64,
    pub s1_x_period_s: f64,
    pub s1_y_amp_m: f64,
    pub s1_y_period_s: f64,
    pub s2_spin_rate_rad_s: f64,
    pub s2_x_amp_m: f64,
    pub s2_x_period_s: f64,
    pub s2_y_amp_m: f64,
    pub s2_y_period_s: f64,
    pub s3_spin_min_rad_s: f64,
    pub s3_spin_max_rad_s: f64,
    pub s3_spin_scale: f64,
    pub s4_spin_min_rad_s: f64,
    pub s4_spin_max_rad_s: f64,
    pub s4_spin_scale: f64,
    pub max_speed_mps: Option<f64>,
    pub max_accel_mps2: Option<f64>,
    pub max_angular_accel_radps2: Option<f64>,
    pub actuator_tau_s: Option<f64>,
}

impl Default for ExamScenario {
    fn default() -> Self {
        Self {
            id: "s3_default".to_string(),
            mode: "s3_variable_spin".to_string(),
            duration_s: 20.0,
            base_distance_m: 3.0,
            origin_offset_xyz: [0.0; 3],
            phase_offset_s: 0.0,
            initial_spin_rad: 0.0,
            spin_dir: 1.0,
            x_scale: 1.0,
            y_scale: 1.0,
            x_limit_m: 0.52,
            y_limit_m: 0.42,
            max_distance_m: None,
            static_duration_s: 5.0,
            ramp_duration_s: 1.0,
            s1_x_amp_m: 0.50,
            s1_x_period_s: 3.5,
            s1_y_amp_m: 0.25,
            s1_y_period_s: 6.0,
            s2_spin_rate_rad_s: 4.0,
            s2_x_amp_m: 0.35,
            s2_x_period_s: 4.0,
            s2_y_amp_m: 0.15,
            s2_y_period_s: 5.5,
            s3_spin_min_rad_s: -1.2,
            s3_spin_max_rad_s: 7.2,
            s3_spin_scale: 1.0,
            s4_spin_min_rad_s: -18.0,
            s4_spin_max_rad_s: 20.0,
            s4_spin_scale: 1.0,
            max_speed_mps: None,
            max_accel_mps2: None,
            max_angular_accel_radps2: None,
            actuator_tau_s: None,
        }
    }
}

impl ExamScenario {
    /// Returns `(max_speed_mps, max_accel_mps2, max_angular_accel_radps2, actuator_tau_s)`.
    pub fn chassis_limits(&self) -> (f64, f64, f64, f64) {
        let (v, a, alpha, tau) = match self.mode.as_str() {
            "s1_static_linear" => (1.5, 2.5, 0.0, 0.050),
            "s2_steady_spin" => (1.2, 2.5, 6.0, 0.050),
            "s3_variable_spin" => (2.0, 3.5, 6.0, 0.050),
            "s4_agile_spin" => (5.0, 9.81, 45.0, 0.025),
            other => panic!("Unsupported exam scenario mode: {other}"),
        };
        (
            self.max_speed_mps.unwrap_or(v).max(0.05),
            self.max_accel_mps2.unwrap_or(a).max(0.1),
            self.max_angular_accel_radps2.unwrap_or(alpha).max(0.0),
            self.actuator_tau_s.unwrap_or(tau).max(1e-4),
        )
    }

    pub fn effective_max_distance_m(&self) -> Option<f64> {
        self.max_distance_m
            .or_else(|| (self.mode == "s4_agile_spin").then_some(7.0))
            .filter(|v| v.is_finite() && *v > 0.0)
    }
}

#[derive(Resource, Debug, Clone)]
pub struct ExamConfig {
    pub scenario: ExamScenario,
    pub duration_s: f64,
    pub tail_s: f64,
    pub truth_path: Option<PathBuf>,
}

impl ExamConfig {
    pub fn from_env() -> Option<Self> {
        let scenario_env = std::env::var("DAEDALUS_EXAM_SCENARIO").ok()?;
        let scenario_env = scenario_env.trim();
        if scenario_env.is_empty() {
            return None;
        }
        let raw = fs::read_to_string(scenario_env)
            .unwrap_or_else(|e| panic!("failed to read DAEDALUS_EXAM_SCENARIO {scenario_env}: {e}"));
        let scenario: ExamScenario = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("failed to parse DAEDALUS_EXAM_SCENARIO {scenario_env}: {e}"));

        let duration_s = std::env::var("DAEDALUS_EXAM_DURATION_S")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(scenario.duration_s);

        let tail_s = std::env::var("DAEDALUS_EXAM_TAIL_S")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.8);

        let truth_path = std::env::var("DAEDALUS_TRUTH_TRACE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);

        Some(Self {
            scenario,
            duration_s,
            tail_s,
            truth_path,
        })
    }

    pub fn target_pos_aim(&self, t: f64) -> Vec3 {
        let ((x_ref, _, _), (y_ref, _, _), _) = desired_motion_ref(&self.scenario, t);
        Vec3::new(
            (self.scenario.origin_offset_xyz[0] + x_ref) as f32,
            (self.scenario.base_distance_m + self.scenario.origin_offset_xyz[1] + y_ref) as f32,
            (EXAM_TARGET_ROOT_Y_BEVY as f64 + self.scenario.origin_offset_xyz[2]) as f32,
        )
    }

    pub fn target_pos_bevy(&self, t: f64) -> Vec3 {
        aim_vec_to_bevy(self.target_pos_aim(t))
    }

    pub fn initial_target_pos_bevy(&self) -> Vec3 {
        self.target_pos_bevy(0.0)
    }
}

#[inline]
fn smoothstep_derivs(t: f64, duration_s: f64) -> (f64, f64, f64) {
    let dur = duration_s.max(1e-3);
    let u = t / dur;
    if u <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if u >= 1.0 {
        return (1.0, 0.0, 0.0);
    }
    (
        u * u * (3.0 - 2.0 * u),
        6.0 * u * (1.0 - u) / dur,
        6.0 * (1.0 - 2.0 * u) / (dur * dur),
    )
}

#[inline]
fn ramped_axis(
    (s, ds, d2s): (f64, f64, f64),
    scale: f64,
    lim: f64,
    p_raw: f64,
    v_raw: f64,
    a_raw: f64,
) -> (f64, f64, f64) {
    (
        (s * scale * p_raw).clamp(-lim, lim),
        scale * (ds * p_raw + s * v_raw),
        scale * (d2s * p_raw + 2.0 * ds * v_raw + s * a_raw),
    )
}

/// Smooth analytical reference `((x, vx, ax), (y, vy, ay), (omega, alpha))` in `W_aim`.
pub fn desired_motion_ref(cfg: &ExamScenario, t: f64) -> ((f64, f64, f64), (f64, f64, f64), (f64, f64)) {
    let ts = t + cfg.phase_offset_s;
    let ramp_s = cfg.ramp_duration_s.max(1e-3);

    match cfg.mode.as_str() {
        "s1_static_linear" => {
            if t < cfg.static_duration_s {
                return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0));
            }
            let tm = t - cfg.static_duration_s;
            let ss = smoothstep_derivs(tm, ramp_s);
            let ph = tm + cfg.phase_offset_s;
            let wx = 2.0 * PI / cfg.s1_x_period_s;
            let wy = 2.0 * PI / cfg.s1_y_period_s;
            let px = cfg.s1_x_amp_m * (wx * ph).sin();
            let py = cfg.s1_y_amp_m * (wy * ph).sin();
            (
                ramped_axis(ss, cfg.x_scale, cfg.x_limit_m, px, cfg.s1_x_amp_m * wx * (wx * ph).cos(), -wx * wx * px),
                ramped_axis(ss, cfg.y_scale, cfg.y_limit_m, py, cfg.s1_y_amp_m * wy * (wy * ph).cos(), -wy * wy * py),
                (0.0, 0.0),
            )
        }
        "s2_steady_spin" => {
            let ss = smoothstep_derivs(t, ramp_s);
            let wx = 2.0 * PI / cfg.s2_x_period_s;
            let wy = 2.0 * PI / cfg.s2_y_period_s;
            let px = cfg.s2_x_amp_m * (wx * ts).sin();
            let py = cfg.s2_y_amp_m * (wy * ts + 0.8).sin();
            (
                ramped_axis(ss, cfg.x_scale, cfg.x_limit_m, px, cfg.s2_x_amp_m * wx * (wx * ts).cos(), -wx * wx * px),
                ramped_axis(ss, cfg.y_scale, cfg.y_limit_m, py, cfg.s2_y_amp_m * wy * (wy * ts + 0.8).cos(), -wy * wy * py),
                (cfg.spin_dir * cfg.s2_spin_rate_rad_s, 0.0),
            )
        }
        "s3_variable_spin" => {
            let ss = smoothstep_derivs(t, ramp_s);
            let (wx1, wx2) = (2.0 * PI / 3.4, 2.0 * PI / 1.9);
            let (wy1, wy2) = (2.0 * PI / 4.5, 2.0 * PI / 2.3);
            let (ws1, ws2) = (2.0 * PI / 3.6, 2.0 * PI / 1.9);
            let (px1, px2) = (0.38 * (wx1 * ts).sin(), 0.10 * (wx2 * ts + 0.7).sin());
            let (py1, py2) = (0.24 * (wy1 * ts + 1.1).sin(), 0.08 * (wy2 * ts + 2.2).sin());
            let raw_spin = 3.6 + 2.1 * (ws1 * ts).sin() + 1.4 * (ws2 * ts + 0.8).sin();
            let raw_alpha = 2.1 * ws1 * (ws1 * ts).cos() + 1.4 * ws2 * (ws2 * ts + 0.8).cos();
            let clamped = raw_spin.clamp(cfg.s3_spin_min_rad_s, cfg.s3_spin_max_rad_s);
            let alpha_ff = if raw_spin > cfg.s3_spin_min_rad_s && raw_spin < cfg.s3_spin_max_rad_s {
                cfg.spin_dir * cfg.s3_spin_scale * raw_alpha
            } else {
                0.0
            };
            (
                ramped_axis(
                    ss,
                    cfg.x_scale,
                    cfg.x_limit_m,
                    px1 + px2,
                    0.38 * wx1 * (wx1 * ts).cos() + 0.10 * wx2 * (wx2 * ts + 0.7).cos(),
                    -wx1 * wx1 * px1 - wx2 * wx2 * px2,
                ),
                ramped_axis(
                    ss,
                    cfg.y_scale,
                    cfg.y_limit_m,
                    py1 + py2,
                    0.24 * wy1 * (wy1 * ts + 1.1).cos() + 0.08 * wy2 * (wy2 * ts + 2.2).cos(),
                    -wy1 * wy1 * py1 - wy2 * wy2 * py2,
                ),
                (cfg.spin_dir * cfg.s3_spin_scale * clamped, alpha_ff),
            )
        }
        "s4_agile_spin" => {
            let ss = smoothstep_derivs(t, ramp_s);
            let (wx1, wx2) = (2.0 * PI / 6.2, 2.0 * PI / 2.65);
            let (wy1, wy2) = (2.0 * PI / 4.8, 2.0 * PI / 2.15);
            let (ws1, ws2) = (2.0 * PI / 3.1, 2.0 * PI / 1.45);
            let (px1, px2) = (3.70 * (wx1 * ts).sin(), 1.15 * (wx2 * ts + 0.55).sin());
            let (py1, py2) = (1.45 * (wy1 * ts + 3.0).sin(), 0.48 * (wy2 * ts + 1.1).sin());
            let raw_spin = 2.0 + 12.0 * (ws1 * ts).sin() + 6.5 * (ws2 * ts + 0.85).sin();
            let raw_alpha = 12.0 * ws1 * (ws1 * ts).cos() + 6.5 * ws2 * (ws2 * ts + 0.85).cos();
            let clamped = raw_spin.clamp(cfg.s4_spin_min_rad_s, cfg.s4_spin_max_rad_s);
            let alpha_ff = if raw_spin > cfg.s4_spin_min_rad_s && raw_spin < cfg.s4_spin_max_rad_s {
                cfg.spin_dir * cfg.s4_spin_scale * raw_alpha
            } else {
                0.0
            };
            (
                ramped_axis(
                    ss,
                    cfg.x_scale,
                    cfg.x_limit_m,
                    px1 + px2,
                    3.70 * wx1 * (wx1 * ts).cos() + 1.15 * wx2 * (wx2 * ts + 0.55).cos(),
                    -wx1 * wx1 * px1 - wx2 * wx2 * px2,
                ),
                ramped_axis(
                    ss,
                    cfg.y_scale,
                    cfg.y_limit_m,
                    py1 + py2,
                    1.45 * wy1 * (wy1 * ts + 3.0).cos() + 0.48 * wy2 * (wy2 * ts + 1.1).cos(),
                    -wy1 * wy1 * py1 - wy2 * wy2 * py2,
                ),
                (cfg.spin_dir * cfg.s4_spin_scale * clamped, alpha_ff),
            )
        }
        other => panic!("Unsupported exam scenario mode: {other}"),
    }
}

/// 2nd-order Newtonian RM infantry chassis integrator with acceleration feedforward,
/// generalized friction-circle coupling, first-order motor torque lag, and soft lookahead braking.
#[derive(Debug, Copy, Clone)]
pub struct ExamChassisState {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub ax: f64,
    pub ay: f64,
    pub yaw: f64,
    pub omega: f64,
    pub alpha: f64,
}

impl ExamChassisState {
    pub fn new(cfg: &ExamScenario) -> Self {
        let ((x, vx, _), (y, vy, _), (omega_ref, _)) = desired_motion_ref(cfg, 0.0);
        let omega = match cfg.mode.as_str() {
            "s2_steady_spin" | "s3_variable_spin" | "s4_agile_spin" => omega_ref,
            _ => 0.0,
        };
        Self {
            x,
            y,
            vx,
            vy,
            ax: 0.0,
            ay: 0.0,
            yaw: cfg.initial_spin_rad,
            omega,
            alpha: 0.0,
        }
    }

    pub fn pos_aim(&self, cfg: &ExamScenario) -> Vec3 {
        Vec3::new(
            (cfg.origin_offset_xyz[0] + self.x) as f32,
            (cfg.base_distance_m + cfg.origin_offset_xyz[1] + self.y) as f32,
            (EXAM_TARGET_ROOT_Y_BEVY as f64 + cfg.origin_offset_xyz[2]) as f32,
        )
    }

    pub fn step(&mut self, cfg: &ExamScenario, t: f64, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        if cfg.mode == "s1_static_linear" && t < cfg.static_duration_s {
            *self = Self { yaw: self.yaw, ..Self::new(cfg) };
            return;
        }

        let (v_max, a_max, alpha_max, tau) = cfg.chassis_limits();
        let ((x_ref, vx_ref, ax_ref), (y_ref, vy_ref, ay_ref), (omega_ref, alpha_ref)) =
            desired_motion_ref(cfg, t);

        // Critically damped PD + analytical acceleration feedforward (stable margin at tau=50ms).
        let mut a_cmd_x = ax_ref + 12.0 * (vx_ref - self.vx) + 36.0 * (x_ref - self.x);
        let mut a_cmd_y = ay_ref + 12.0 * (vy_ref - self.vy) + 36.0 * (y_ref - self.y);
        let mut alpha_cmd = alpha_ref + 8.0 * (omega_ref - self.omega);

        // Soft lookahead braking accounting for actuator lag and friction-circle headroom.
        let brake_a = (0.45 * a_max).max(1e-3);
        let p_stop_x = self.x + self.vx * self.vx.abs() / (2.0 * brake_a) + 2.0 * self.vx * tau;
        let p_stop_y = self.y + self.vy * self.vy.abs() / (2.0 * brake_a) + 2.0 * self.vy * tau;
        let brake_x = (p_stop_x > cfg.x_limit_m && self.vx > 0.0)
            || (p_stop_x < -cfg.x_limit_m && self.vx < 0.0);
        let brake_y = (p_stop_y > cfg.y_limit_m && self.vy > 0.0)
            || (p_stop_y < -cfg.y_limit_m && self.vy < 0.0);
        if brake_x || brake_y {
            a_cmd_x = if brake_x {
                -a_max * self.vx.signum()
            } else {
                a_cmd_x.clamp(-0.5 * a_max, 0.5 * a_max)
            };
            a_cmd_y = if brake_y {
                -a_max * self.vy.signum()
            } else {
                a_cmd_y.clamp(-0.5 * a_max, 0.5 * a_max)
            };
            if alpha_max > 0.0 {
                alpha_cmd = alpha_cmd.clamp(-0.35 * alpha_max, 0.35 * alpha_max);
            }
        }

        if let Some(r_max) = cfg.effective_max_distance_m() {
            let wx = cfg.origin_offset_xyz[0] + self.x;
            let wy = cfg.base_distance_m + cfg.origin_offset_xyz[1] + self.y;
            let r = wx.hypot(wy);
            if r > 1e-6 {
                let (rx, ry) = (wx / r, wy / r);
                let vr = rx * self.vx + ry * self.vy;
                let r_stop = r + vr * vr.abs() / (2.0 * brake_a) + 2.0 * vr * tau;
                if r_stop > r_max && vr > 0.0 {
                    let (tx, ty) = (-ry, rx);
                    let at = (tx * a_cmd_x + ty * a_cmd_y).clamp(-0.5 * a_max, 0.5 * a_max);
                    a_cmd_x = -a_max * rx + at * tx;
                    a_cmd_y = -a_max * ry + at * ty;
                    if alpha_max > 0.0 {
                        alpha_cmd = alpha_cmd.clamp(-0.35 * alpha_max, 0.35 * alpha_max);
                    }
                }
            }
        }

        // Lag-aware speed cap: cancel outward radial acceleration before actuator lag breaches v_max.
        let v_norm = self.vx.hypot(self.vy);
        if v_norm > 1e-9 {
            let (ux, uy) = (self.vx / v_norm, self.vy / v_norm);
            let a_rad = ux * self.ax + uy * self.ay;
            let v_lag = v_norm + a_rad.max(0.0) * tau;
            let v_soft = (v_max - 0.04).max(0.05);
            if v_lag > v_soft {
                let a_rad_cap = (2.0 * (v_soft - v_lag) / tau).max(-a_max);
                let v_dot_a = ux * a_cmd_x + uy * a_cmd_y;
                if v_dot_a > a_rad_cap {
                    let diff = v_dot_a - a_rad_cap;
                    a_cmd_x -= ux * diff;
                    a_cmd_y -= uy * diff;
                }
            }
        }

        // Generalized friction-circle coupling: (||a|| / a_max)^2 + (|alpha| / alpha_max)^2 <= 1.
        if alpha_max > 1e-6 {
            let combined = (a_cmd_x.hypot(a_cmd_y) / a_max).hypot(alpha_cmd.abs() / alpha_max);
            if combined > 1.0 {
                let s = 1.0 / combined;
                a_cmd_x *= s;
                a_cmd_y *= s;
                alpha_cmd *= s;
            }
        } else {
            let lin_norm = a_cmd_x.hypot(a_cmd_y);
            if lin_norm > a_max {
                let s = a_max / lin_norm;
                a_cmd_x *= s;
                a_cmd_y *= s;
            }
            alpha_cmd = 0.0;
        }

        // First-order motor torque lag preserves the convex friction-circle invariant.
        let beta = (dt / tau).clamp(0.0, 1.0);
        let (ax_prev, ay_prev, alpha_prev) = (self.ax, self.ay, self.alpha);
        self.ax = ax_prev + beta * (a_cmd_x - ax_prev);
        self.ay = ay_prev + beta * (a_cmd_y - ay_prev);
        self.alpha = alpha_prev + beta * (alpha_cmd - alpha_prev);

        // Velocity-Verlet integration.
        self.x += self.vx * dt + 0.5 * ax_prev * dt * dt;
        self.y += self.vy * dt + 0.5 * ay_prev * dt * dt;
        self.vx += 0.5 * (ax_prev + self.ax) * dt;
        self.vy += 0.5 * (ay_prev + self.ay) * dt;
        self.yaw += self.omega * dt + 0.5 * alpha_prev * dt * dt;
        self.omega += 0.5 * (alpha_prev + self.alpha) * dt;
    }
}

#[derive(Resource)]
pub struct ExamFramePacer {
    enabled: bool,
    frame_period: Duration,
    next_deadline: Option<Instant>,
}

impl ExamFramePacer {
    pub fn new(enabled: bool, frame_period: Duration) -> Self {
        Self {
            enabled,
            frame_period,
            next_deadline: None,
        }
    }
}

pub fn exam_realtime_pace_system(
    runtime: Option<Res<ExamRuntime>>,
    mut pacer: Option<ResMut<ExamFramePacer>>,
) {
    let Some(pacer) = pacer.as_deref_mut() else {
        return;
    };
    let active = runtime
        .as_deref()
        .is_some_and(|rt| rt.started && !rt.finished);
    if !pacer.enabled || !active {
        pacer.next_deadline = None;
        return;
    }
    let now = Instant::now();
    if let Some(deadline) = pacer.next_deadline {
        if now < deadline {
            std::thread::sleep(deadline - now);
            pacer.next_deadline = Some(deadline + pacer.frame_period);
        } else {
            pacer.next_deadline = Some(now + pacer.frame_period);
        }
    } else {
        pacer.next_deadline = Some(now + pacer.frame_period);
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LauncherShotTrigger {
    pub shot_id: u32,
    pub request_ns: u64,
    pub fire_ns: u64,
    pub bullet_speed_mps: f32,
    pub heat_before: f32,
    pub heat_after: f32,
    pub heat_limit: f32,
    pub shot_interval_us: u32,
}

#[derive(Resource, Debug, Clone)]
pub struct ExamLauncher {
    pub single_shot_heat: f32,
    pub heat_limit: f32,
    pub cooling_rate: f32,
    pub max_fire_frequency_hz: f32,
    pub min_fire_interval_s: f64,
    pub fire_delay_s: f64,
    pub bullet_speed_mps: f32,
    pub fire_intent: bool,
    pub current_heat: f32,
    pub shot_count: u32,
    pub pending_fire: bool,
    pub pending_request_ns: u64,
    pub pending_fire_time_s: f64,
    pub next_fire_request_s: f64,
    pub last_fire_s: Option<f64>,
    pub last_fire_ns: u64,
    pub last_shot_interval_us: u32,
    /// 0=None, 1=Pending, 2=RateLimit, 3=HeatLimit.
    pub last_reject_reason: u8,
}

impl ExamLauncher {
    pub fn from_config(config: &SimulationConfig) -> Self {
        let p = &config.projectile;
        let max_hz = p.max_fire_frequency_hz.max(0.0);
        Self {
            single_shot_heat: p.single_shot_heat.max(0.0),
            heat_limit: p.shooter_heat_limit.max(0.0),
            cooling_rate: p.shooter_cooling_value.max(0.0),
            max_fire_frequency_hz: max_hz,
            min_fire_interval_s: if max_hz > 0.0 {
                1.0 / (max_hz as f64)
            } else {
                0.0
            },
            fire_delay_s: (p.fire_delay_ms.max(0.0) as f64) * 1e-3,
            bullet_speed_mps: p.speed.max(0.0),
            fire_intent: false,
            current_heat: 0.0,
            shot_count: 0,
            pending_fire: false,
            pending_request_ns: 0,
            pending_fire_time_s: 0.0,
            next_fire_request_s: 0.0,
            last_fire_s: None,
            last_fire_ns: 0,
            last_shot_interval_us: 0,
            last_reject_reason: 0,
        }
    }

    #[inline]
    pub fn set_fire_intent(&mut self, fire: bool) {
        self.fire_intent = fire;
    }

    #[inline]
    fn reject_reason(&self, now_s: f64) -> Option<u8> {
        if self.pending_fire {
            return Some(1);
        }
        if self.min_fire_interval_s > 0.0 && now_s + 1e-9 < self.next_fire_request_s {
            return Some(2);
        }
        if self.heat_limit > 0.0 && self.current_heat + self.single_shot_heat >= self.heat_limit {
            return Some(3);
        }
        None
    }

    #[inline]
    pub fn can_fire_now(&self, now_s: f64) -> bool {
        self.reject_reason(now_s).is_none()
    }

    fn promote_due_shot(&mut self, now_s: f64, now_ns: u64) -> Option<LauncherShotTrigger> {
        if !self.pending_fire || now_s + 1e-9 < self.pending_fire_time_s {
            return None;
        }
        self.pending_fire = false;
        let interval_us = match self.last_fire_s {
            Some(prev) if now_s > prev => ((now_s - prev) * 1e6).round().clamp(0.0, u32::MAX as f64) as u32,
            _ => 0,
        };
        self.last_fire_s = Some(now_s);
        self.last_fire_ns = now_ns;
        self.last_shot_interval_us = interval_us;

        let heat_before = self.current_heat;
        self.current_heat += self.single_shot_heat;
        self.shot_count += 1;
        Some(LauncherShotTrigger {
            shot_id: self.shot_count,
            request_ns: self.pending_request_ns,
            fire_ns: now_ns,
            bullet_speed_mps: self.bullet_speed_mps,
            heat_before,
            heat_after: self.current_heat,
            heat_limit: self.heat_limit,
            shot_interval_us: interval_us,
        })
    }

    pub fn step(
        &mut self,
        now_s: f64,
        now_ns: u64,
        dt_s: f64,
        allow_new_fire: bool,
    ) -> Option<LauncherShotTrigger> {
        if dt_s > 0.0 {
            self.current_heat = (self.current_heat - self.cooling_rate * (dt_s as f32)).max(0.0);
        }
        let mut emitted = self.promote_due_shot(now_s, now_ns);
        if self.fire_intent && allow_new_fire {
            match self.reject_reason(now_s) {
                None => {
                    self.pending_fire = true;
                    self.pending_request_ns = now_ns;
                    self.pending_fire_time_s = now_s + self.fire_delay_s;
                    self.next_fire_request_s = now_s + self.min_fire_interval_s;
                    self.last_reject_reason = 0;
                    if emitted.is_none() {
                        emitted = self.promote_due_shot(now_s, now_ns);
                    }
                }
                Some(reason) => {
                    self.last_reject_reason = reason;
                }
            }
        }
        emitted
    }
}

#[derive(Resource)]
pub struct ExamRuntime {
    pub started: bool,
    pub sim_s: f64,
    pub sim_ns: u64,
    pub chassis: ExamChassisState,
    pub spin_phase: f64,
    pub current_vel_aim: Vec3,
    pub current_omega_z: f64,
    pub meta_written: bool,
    pub last_written_us: Option<u64>,
    pub finished: bool,
    truth_writer: Option<BufWriter<File>>,
    events_writer: Option<BufWriter<File>>,
    rows_since_flush: usize,
}

impl ExamRuntime {
    pub fn new(cfg: &ExamConfig) -> Self {
        let truth_writer = cfg.truth_path.as_ref().map(|path| {
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .unwrap_or_else(|e| panic!("failed to create truth dir {parent:?}: {e}"));
            }
            let file = File::create(path)
                .unwrap_or_else(|e| panic!("failed to create truth trace {path:?}: {e}"));
            let mut writer = BufWriter::new(file);
            writer
                .write_all(TRUTH_HEADER.as_bytes())
                .unwrap_or_else(|e| panic!("failed to write truth header: {e}"));
            writer.flush().ok();
            writer
        });
        let events_writer = cfg.truth_path.as_ref().map(|path| {
            let ep = events_path_for(path);
            let file = File::create(&ep)
                .unwrap_or_else(|e| panic!("failed to create bevy events log {ep:?}: {e}"));
            BufWriter::new(file)
        });

        let chassis = ExamChassisState::new(&cfg.scenario);
        Self {
            started: false,
            sim_s: 0.0,
            sim_ns: 1_000_000,
            spin_phase: chassis.yaw,
            chassis,
            current_vel_aim: Vec3::ZERO,
            current_omega_z: 0.0,
            meta_written: false,
            last_written_us: None,
            finished: false,
            truth_writer,
            events_writer,
            rows_since_flush: 0,
        }
    }

    pub fn log_launch_event(
        &mut self,
        shot: LauncherShotTrigger,
        muzzle_pos_aim: Vec3,
        muzzle_dir_aim: Vec3,
    ) {
        if let Some(w) = &mut self.events_writer {
            let line = serde_json::json!({
                "t": "launch",
                "shot_id": shot.shot_id,
                "req_us": shot.request_ns / 1000,
                "fire_us": shot.fire_ns / 1000,
                "v": shot.bullet_speed_mps,
                "hb": shot.heat_before,
                "ha": shot.heat_after,
                "hl": shot.heat_limit,
                "muzzle_pos": [muzzle_pos_aim.x, muzzle_pos_aim.y, muzzle_pos_aim.z],
                "muzzle_dir": [muzzle_dir_aim.x, muzzle_dir_aim.y, muzzle_dir_aim.z],
            });
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn log_impact_event(
        &mut self,
        shot_id: u64,
        plate: &str,
        hit: bool,
        core_hit: bool,
        outcome: &str,
        t_hit_us: u64,
        v_n: f32,
        u_m: f32,
        v_m: f32,
        panel_x_m: f32,
        panel_y_m: f32,
    ) {
        if let Some(w) = &mut self.events_writer {
            let line = serde_json::json!({
                "t": "impact",
                "shot_id": shot_id,
                "plate": plate,
                "hit": hit,
                "core_hit": core_hit,
                "outcome": outcome,
                "t_hit_us": t_hit_us,
                "v_n": v_n,
                "u_m": u_m,
                "v_m": v_m,
                "panel_x_m": panel_x_m,
                "panel_y_m": panel_y_m,
            });
            let _ = writeln!(w, "{line}");
            let _ = w.flush();
        }
    }

    fn flush_all(&mut self) {
        if let Some(w) = &mut self.truth_writer {
            let _ = w.flush();
            self.rows_since_flush = 0;
        }
        if let Some(w) = &mut self.events_writer {
            let _ = w.flush();
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct TruthCameraMeta {
    width: u32,
    height: u32,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

#[derive(Debug, Clone, Serialize)]
struct TruthPlateLocal {
    name: String,
    center: [f32; 3],
    normal: [f32; 3],
    u_axis: [f32; 3],
    v_axis: [f32; 3],
    /// Ordered `[TL, BL, BR, TR]` looking into the plate from outside.
    corners: [[f32; 3]; 4],
}

#[derive(Debug, Clone, Serialize)]
struct TruthMeta {
    coordinate_frame: &'static str,
    scenario_id: String,
    mode: String,
    camera: TruthCameraMeta,
    target_color: u8,
    target_number: u8,
    strike_half_width_m: f64,
    strike_half_height_m: f64,
    core_half_width_m: f64,
    core_half_height_m: f64,
    min_impact_normal_speed_mps: f64,
    min_detection_interval_s: f64,
    bullet_speed_mps: f64,
    plates_local: Vec<TruthPlateLocal>,
}

#[derive(Debug, Clone, Serialize)]
struct BevyStatsFile {
    launches: u32,
    accurate_hits: u32,
    low_vn_rejected: u32,
    cooldown_rejected: u32,
}

fn meta_path_for(truth_path: &Path) -> PathBuf {
    let mut s = truth_path.as_os_str().to_os_string();
    s.push(".meta.json");
    PathBuf::from(s)
}

fn stats_path_for(truth_path: &Path) -> PathBuf {
    let mut s = truth_path.as_os_str().to_os_string();
    s.push(".bevy_stats.json");
    PathBuf::from(s)
}

fn events_path_for(truth_path: &Path) -> PathBuf {
    let mut s = truth_path.as_os_str().to_os_string();
    s.push(".bevy_events.jsonl");
    PathBuf::from(s)
}

/// Computes `(center, normal, u_axis, v_axis, [TL, BL, BR, TR])` in W_aim vehicle-local frame.
fn order_plate_local_aim(name: String, pts_aim: [Vec3; 4]) -> TruthPlateLocal {
    let center = (pts_aim[0] + pts_aim[1] + pts_aim[2] + pts_aim[3]) * 0.25;
    let mut normal = (pts_aim[1] - pts_aim[0]).cross(pts_aim[2] - pts_aim[0]);
    if normal.length_squared() < 1e-10 {
        normal = (pts_aim[2] - pts_aim[0]).cross(pts_aim[3] - pts_aim[0]);
    }
    normal = normal.normalize_or_zero();
    let radial_xy = Vec3::new(center.x, center.y, 0.0);
    if normal.dot(radial_xy) < 0.0 {
        normal = -normal;
    }
    // Looking into the outward normal from outside: viewer's right = Z x normal, viewer's up = normal x u.
    let u_axis = Vec3::Z.cross(normal).normalize_or_zero();
    let v_axis = normal.cross(u_axis).normalize_or_zero();

    let mut tl = pts_aim[0];
    let mut bl = pts_aim[0];
    let mut br = pts_aim[0];
    let mut tr = pts_aim[0];
    for p in pts_aim {
        let rel = p - center;
        let u = rel.dot(u_axis);
        let v = rel.dot(v_axis);
        if u < 0.0 && v >= 0.0 {
            tl = p;
        } else if u < 0.0 && v < 0.0 {
            bl = p;
        } else if u >= 0.0 && v < 0.0 {
            br = p;
        } else {
            tr = p;
        }
    }

    TruthPlateLocal {
        name,
        center: center.to_array(),
        normal: normal.to_array(),
        u_axis: u_axis.to_array(),
        v_axis: v_axis.to_array(),
        corners: [tl.to_array(), bl.to_array(), br.to_array(), tr.to_array()],
    }
}

pub fn sync_controlled_first_person_visibility(
    mode: Res<CameraMode>,
    mut controlled_visuals: Query<&mut Visibility, With<ControlledVisualRoot>>,
) {
    let desired = if mode.0 == FollowingType::Robot {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    for mut vis in &mut controlled_visuals {
        if *vis != desired {
            *vis = desired;
        }
    }
}

fn exam_step_target(
    time: Res<Time>,
    cfg: Res<ExamConfig>,
    mut runtime: ResMut<ExamRuntime>,
    #[cfg(feature = "talos")] talos_ctx: Option<Res<crate::talos::capture::TalosCaptureContext>>,
    mut targets: Query<&mut Transform, With<ExamTarget>>,
) {
    if !runtime.started {
        #[cfg(feature = "talos")]
        let consumer_ready = talos_ctx
            .as_ref()
            .and_then(|ctx| ctx.publisher.lock().ok())
            .is_some_and(|pub_guard| pub_guard.has_consumer_consumed_frame());
        #[cfg(not(feature = "talos"))]
        let consumer_ready = true;

        if consumer_ready {
            runtime.started = true;
            info!(
                "[exam-bevy] scenario={} started (duration={:.2}s tail={:.2}s)",
                cfg.scenario.id, cfg.duration_s, cfg.tail_s
            );
        }
    }

    if runtime.started && !runtime.finished {
        let dt = time.delta_secs_f64();
        if dt > 0.0 {
            let t_now = runtime.sim_s;
            runtime.chassis.step(&cfg.scenario, t_now, dt);
            runtime.sim_s += dt;
            runtime.sim_ns = 1_000_000 + (runtime.sim_s * 1e9).round() as u64;
            runtime.spin_phase = runtime.chassis.yaw;
            runtime.current_vel_aim =
                Vec3::new(runtime.chassis.vx as f32, runtime.chassis.vy as f32, 0.0);
            runtime.current_omega_z = runtime.chassis.omega;
        }
    } else if !runtime.started {
        runtime.current_vel_aim = Vec3::ZERO;
        runtime.current_omega_z = 0.0;
    }

    let pos_aim = runtime.chassis.pos_aim(&cfg.scenario);
    let pos_bevy = aim_vec_to_bevy(pos_aim);
    let rot_bevy = Quat::from_rotation_y(runtime.spin_phase as f32);
    for mut tf in &mut targets {
        tf.translation = pos_bevy;
        tf.rotation = rot_bevy;
    }
}

fn is_descendant_of(mut entity: Entity, root: Entity, child_of: &Query<&ChildOf>) -> bool {
    while let Ok(parent) = child_of.get(entity) {
        let p = parent.parent();
        if p == root {
            return true;
        }
        entity = p;
    }
    false
}

fn exam_record_truth_tick(
    cfg: Res<ExamConfig>,
    sim_config: Res<SimulationConfig>,
    mut runtime: ResMut<ExamRuntime>,
    cam_query: Query<&GlobalTransform, With<CaptureSource>>,
    target_query: Query<(Entity, &GlobalTransform), With<ExamTarget>>,
    armor_roots: Query<(Entity, &Armor, &ArmorParts)>,
    markers: Query<(&MarkerData, &GlobalTransform)>,
    child_of: Query<&ChildOf>,
) {
    if runtime.finished {
        return;
    }
    let Ok((target_entity, target_global)) = target_query.single() else {
        return;
    };

    if !runtime.meta_written {
        let inv_target = target_global.affine().inverse();
        let mut plates = Vec::new();
        for (armor_entity, armor, parts) in &armor_roots {
            if !is_descendant_of(armor_entity, target_entity, &child_of) {
                continue;
            }
            let Ok((marker_data, marker_global)) = markers.get(parts.marker()) else {
                continue;
            };
            let pts_aim = marker_data.0.map(|v| {
                let p_world_bevy = marker_global.transform_point(v);
                let p_local_bevy = inv_target.transform_point3(p_world_bevy);
                bevy_vec_to_aim(p_local_bevy)
            });
            plates.push(order_plate_local_aim(armor.name.clone(), pts_aim));
        }

        if plates.len() == 4 {
            plates.sort_by(|a, b| a.name.cmp(&b.name));
            if let Some(truth_path) = &cfg.truth_path {
                let intr = compute_camera_intrinsics(
                    IMAGE_WIDTH,
                    IMAGE_HEIGHT,
                    sim_config.camera.fov.to_radians(),
                );
                let meta = TruthMeta {
                    coordinate_frame: "W_aim_right_forward_up",
                    scenario_id: cfg.scenario.id.clone(),
                    mode: cfg.scenario.mode.clone(),
                    camera: TruthCameraMeta {
                        width: intr.width,
                        height: intr.height,
                        fx: intr.fx,
                        fy: intr.fy,
                        cx: intr.cx,
                        cy: intr.cy,
                    },
                    target_color: 1,
                    target_number: 2,
                    strike_half_width_m: 0.0675,
                    strike_half_height_m: 0.0625,
                    core_half_width_m: 0.0675,
                    core_half_height_m: 0.028,
                    min_impact_normal_speed_mps: RM2027_MIN_IMPACT_NORMAL_SPEED_MPS as f64,
                    min_detection_interval_s: RM2027_MIN_DETECTION_INTERVAL_S,
                    bullet_speed_mps: sim_config.projectile.speed as f64,
                    plates_local: plates,
                };
                let mp = meta_path_for(truth_path);
                let json = serde_json::to_string_pretty(&meta)
                    .expect("failed to serialize truth_meta.json");
                fs::write(&mp, json + "\n")
                    .unwrap_or_else(|e| panic!("failed to write {mp:?}: {e}"));
                info!("[exam-bevy] wrote truth metadata to {mp:?}");
            }
            runtime.meta_written = true;
        }
    }

    if runtime.started {
        let Ok(cam_global) = cam_query.single() else {
            return;
        };
        let sim_us = runtime.sim_ns / 1000;
        if runtime.last_written_us.is_none_or(|prev| sim_us >= prev + 1000) {
            let cam_pos = bevy_vec_to_aim(cam_global.translation());
            let cam_rot = mat3_row_major(bevy_rot_to_aim_mat3(cam_global.rotation()));
            let veh_pos = bevy_vec_to_aim(target_global.translation());
            let veh_rot = mat3_row_major(bevy_rot_to_aim_mat3(target_global.rotation()));
            let vel = runtime.current_vel_aim;
            let omega_z = runtime.current_omega_z;

            let rt = &mut *runtime;
            if let Some(writer) = &mut rt.truth_writer {
                let _ = writeln!(
                    writer,
                    "{sim_us}\t\
                     {:.7}\t{:.7}\t{:.7}\t\
                     {:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t\
                     {:.7}\t{:.7}\t{:.7}\t\
                     {:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t\
                     {:.6}\t{:.6}\t{:.6}\t{:.6}",
                    cam_pos.x, cam_pos.y, cam_pos.z,
                    cam_rot[0], cam_rot[1], cam_rot[2],
                    cam_rot[3], cam_rot[4], cam_rot[5],
                    cam_rot[6], cam_rot[7], cam_rot[8],
                    veh_pos.x, veh_pos.y, veh_pos.z,
                    veh_rot[0], veh_rot[1], veh_rot[2],
                    veh_rot[3], veh_rot[4], veh_rot[5],
                    veh_rot[6], veh_rot[7], veh_rot[8],
                    vel.x, vel.y, vel.z, omega_z
                );
                rt.rows_since_flush += 1;
                if rt.rows_since_flush >= 200 {
                    let _ = writer.flush();
                    rt.rows_since_flush = 0;
                }
            }
            runtime.last_written_us = Some(sim_us);
        }
    }
}

/// Runs in `FixedPostUpdate` right after tick k's physics step completes, so spawned
/// projectiles start flying on tick k+1 (`[t_k, t_{k+1}]`) with zero tick-phase bias.
#[allow(clippy::too_many_arguments)]
pub fn exam_launcher_step(
    time: Res<Time>,
    cfg: Res<ExamConfig>,
    sim_config: Res<SimulationConfig>,
    mut launcher: ResMut<ExamLauncher>,
    mut runtime: ResMut<ExamRuntime>,
    mut stats: ResMut<ProjectileStatistics>,
    mut commands: Commands,
    setting: Option<Res<crate::components::ProjectileSetting>>,
    infantry: Option<
        Single<
            (&Transform, &LinearVelocity, &AngularVelocity),
            (With<Infantry>, With<Controlled>),
        >,
    >,
    gimbal: Option<
        Single<(&GlobalTransform, &InfantryGimbal), (With<Controlled>, Without<crate::components::InfantryChassis>)>,
    >,
    launch_offset: Option<Single<&Transform, (With<Controlled>, With<InfantryLaunchOffset>)>>,
) {
    if !runtime.started || runtime.finished {
        return;
    }
    let allow_new_fire = runtime.sim_s < cfg.duration_s;
    let Some(shot) = launcher.step(runtime.sim_s, runtime.sim_ns, time.delta_secs_f64(), allow_new_fire) else {
        return;
    };
    let (Some(setting), Some(infantry), Some(gimbal), Some(launch_offset)) =
        (setting, infantry, gimbal, launch_offset)
    else {
        return;
    };
    if let Some((pos_bevy, dir_bevy)) = spawn_17mm_projectile(
        &mut commands,
        &sim_config,
        &setting,
        infantry.0,
        infantry.1,
        infantry.2,
        gimbal.0,
        &launch_offset,
        Some(shot.shot_id as u64),
    ) {
        stats.increase_launch();
        runtime.log_launch_event(shot, bevy_vec_to_aim(pos_bevy), bevy_vec_to_aim(dir_bevy));
    }
}

pub fn exam_finalize_if_finished(
    cfg: Res<ExamConfig>,
    stats: Res<ProjectileStatistics>,
    mut runtime: ResMut<ExamRuntime>,
    mut app_exit: MessageWriter<AppExit>,
) {
    if !runtime.started || runtime.finished || runtime.sim_s < cfg.duration_s + cfg.tail_s {
        return;
    }
    runtime.flush_all();
    if let Some(truth_path) = &cfg.truth_path {
        let sp = stats_path_for(truth_path);
        let stats_json = serde_json::to_string_pretty(&BevyStatsFile {
            launches: stats.launch_count,
            accurate_hits: stats.accurate_count,
            low_vn_rejected: stats.low_vn_rejected_count,
            cooldown_rejected: stats.cooldown_rejected_count,
        })
        .expect("failed to serialize bevy stats");
        let _ = fs::write(&sp, stats_json + "\n");
    }
    info!(
        "[exam-bevy] finished scenario={} sim_s={:.3} bevy_launches={} bevy_hits={} low_vn_rej={} cooldown_rej={}",
        cfg.scenario.id,
        runtime.sim_s,
        stats.launch_count,
        stats.accurate_count,
        stats.low_vn_rejected_count,
        stats.cooldown_rejected_count
    );
    runtime.finished = true;
    app_exit.write(AppExit::Success);
}

pub struct ExamPlugin;

impl Plugin for ExamPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            sync_controlled_first_person_visibility.in_set(crate::systems::GameplaySystems::GameLogic),
        );
        app.add_systems(
            FixedUpdate,
            exam_step_target
                .run_if(resource_exists::<ExamConfig>)
                .in_set(FixedSimSystems::StepClockAndTarget),
        );
        app.add_systems(
            FixedUpdate,
            exam_record_truth_tick
                .run_if(resource_exists::<ExamConfig>)
                .in_set(FixedSimSystems::RecordTruthAndAero),
        );
        app.add_systems(
            FixedPostUpdate,
            exam_launcher_step
                .after(PhysicsSystems::Last)
                .run_if(resource_exists::<ExamConfig>)
                .run_if(resource_exists::<ExamLauncher>),
        );
        app.add_systems(
            Last,
            exam_finalize_if_finished
                .after(advance_talos_frame_stamp)
                .run_if(resource_exists::<ExamConfig>),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::talos::plugin::M_ALIGN_MAT3;

    fn mat3_max_diff(a: Mat3, b: Mat3) -> f32 {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn bevy_to_aim_equals_ros_to_body_times_align() {
        // CameraFrameSync::ToBody(X_FORWARD_Y_LEFT_Z_UP): (-v.y, v.x, v.z)
        let m_ros_to_body = Mat3::from_cols(Vec3::Y, Vec3::NEG_X, Vec3::Z);
        let composed = m_ros_to_body * M_ALIGN_MAT3;
        assert!(
            mat3_max_diff(M_BEVY_TO_AIM, composed) < 1e-6,
            "M_BEVY_TO_AIM={M_BEVY_TO_AIM:?} composed={composed:?}"
        );
        assert!((M_BEVY_TO_AIM.determinant() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bevy_rot_to_aim_yaw_pitch_signs() {
        let yaw = 0.35_f32;
        let q_yaw = Quat::from_rotation_y(yaw);
        let r_yaw = bevy_rot_to_aim_mat3(q_yaw);
        assert!(mat3_max_diff(r_yaw, Mat3::from_rotation_z(yaw)) < 1e-6);
        let fwd_yaw = r_yaw.col(1);
        assert!((fwd_yaw.x.atan2(fwd_yaw.y) + yaw).abs() < 1e-6);
        // AimerMath::BearingYaw = atan2(-dx, dy)
        assert!(((-fwd_yaw.x).atan2(fwd_yaw.y) - yaw).abs() < 1e-6);

        let elev = 0.22_f32;
        let q_elev = Quat::from_rotation_x(elev);
        let r_elev = bevy_rot_to_aim_mat3(q_elev);
        assert!(mat3_max_diff(r_elev, Mat3::from_rotation_x(elev)) < 1e-6);
        let fwd_elev = r_elev.col(1);
        assert!((fwd_elev.z.atan2(fwd_elev.x.hypot(fwd_elev.y)) - elev).abs() < 1e-6);

        // Verify row-major serialization matches entry-by-entry
        let r_comb = bevy_rot_to_aim_mat3(q_yaw * q_elev);
        let rm = mat3_row_major(r_comb);
        assert!((rm[1] - r_comb.col(1).x).abs() < 1e-6);
        assert!((rm[4] - r_comb.col(1).y).abs() < 1e-6);
        assert!((rm[7] - r_comb.col(1).z).abs() < 1e-6);
    }

    #[test]
    fn plate_corner_ordering_is_tl_bl_br_tr() {
        let hw = 0.0675_f32;
        let hh = 0.028_f32;
        let tilt = (-15.0_f32).to_radians();
        let mounts = [
            ("front", Vec3::new(0.0, -0.205, 0.06), 0.0_f32),
            ("right", Vec3::new(0.205, 0.0, 0.11), std::f32::consts::FRAC_PI_2),
            ("back", Vec3::new(0.0, 0.205, 0.06), std::f32::consts::PI),
            ("left", Vec3::new(-0.205, 0.0, 0.11), -std::f32::consts::FRAC_PI_2),
        ];
        for (name, pos, yaw) in mounts {
            let r = Mat3::from_rotation_z(yaw) * Mat3::from_rotation_x(tilt);
            let tl_expected = pos + r * Vec3::new(-hw, 0.0, hh);
            let bl_expected = pos + r * Vec3::new(-hw, 0.0, -hh);
            let br_expected = pos + r * Vec3::new(hw, 0.0, -hh);
            let tr_expected = pos + r * Vec3::new(hw, 0.0, hh);
            // Pass scrambled vertex order
            let plate = order_plate_local_aim(
                name.to_string(),
                [br_expected, tl_expected, tr_expected, bl_expected],
            );
            let u = Vec3::from_array(plate.u_axis);
            let v = Vec3::from_array(plate.v_axis);
            let n = Vec3::from_array(plate.normal);
            assert!(u.cross(v).distance(n) < 1e-5, "{name}: u x v != n");
            assert!(Vec3::from_array(plate.corners[0]).distance(tl_expected) < 1e-5, "{name}: TL");
            assert!(Vec3::from_array(plate.corners[1]).distance(bl_expected) < 1e-5, "{name}: BL");
            assert!(Vec3::from_array(plate.corners[2]).distance(br_expected) < 1e-5, "{name}: BR");
            assert!(Vec3::from_array(plate.corners[3]).distance(tr_expected) < 1e-5, "{name}: TR");
        }
    }

    #[test]
    fn s1_s2_s3_chassis_dynamics_obey_rm_infantry_physics() {
        let dt = 0.001_f64;
        for (mode, expected_v_lim, expected_a_lim, expected_alpha_lim) in [
            ("s1_static_linear", 1.5, 2.5, 0.0),
            ("s2_steady_spin", 1.2, 2.5, 6.0),
            ("s3_variable_spin", 2.0, 3.5, 6.0),
            ("s4_agile_spin", 5.0, 9.81, 45.0),
        ] {
            let mut s: ExamScenario = serde_json::from_str("{}").unwrap();
            s.mode = mode.to_string();
            if mode == "s4_agile_spin" {
                s.base_distance_m = 5.0;
                s.x_limit_m = 5.0;
                s.y_limit_m = 2.0;
            }
            let (v_lim, a_lim, alpha_lim, _) = s.chassis_limits();
            assert!((v_lim - expected_v_lim).abs() < 1e-9);
            assert!((a_lim - expected_a_lim).abs() < 1e-9);
            assert!((alpha_lim - expected_alpha_lim).abs() < 1e-9);

            let mut chassis = ExamChassisState::new(&s);
            let mut max_a_steady = 0.0_f64;
            let mut max_alpha = 0.0_f64;
            let mut max_omega = 0.0_f64;
            let mut max_speed = 0.0_f64;
            let mut min_x = 0.0_f64;
            let mut max_x_pos = 0.0_f64;
            let mut min_y = 0.0_f64;
            let mut max_y_pos = 0.0_f64;
            let mut max_x = 0.0_f64;
            let mut max_y = 0.0_f64;
            let mut max_r = 0.0_f64;
            let steady_start_s = if mode == "s1_static_linear" {
                s.static_duration_s + s.ramp_duration_s
            } else {
                s.ramp_duration_s
            };

            for i in 0..20_000 {
                let t = i as f64 * dt;
                let prev_vx = chassis.vx;
                let prev_vy = chassis.vy;
                let prev_omega = chassis.omega;
                chassis.step(&s, t, dt);

                if mode == "s1_static_linear" && t < s.static_duration_s {
                    assert_eq!((chassis.x, chassis.y, chassis.vx, chassis.vy, chassis.omega), (0.0, 0.0, 0.0, 0.0, 0.0));
                    continue;
                }

                let a_norm = chassis.ax.hypot(chassis.ay);
                let speed = chassis.vx.hypot(chassis.vy);
                let fd_a = ((chassis.vx - prev_vx) / dt).hypot((chassis.vy - prev_vy) / dt);
                let fd_alpha = ((chassis.omega - prev_omega) / dt).abs();

                assert!(a_norm <= a_lim + 1e-6, "{mode} t={t:.3}: a_norm={a_norm:.4} > {a_lim}");
                assert!(fd_a <= a_lim + 1e-3, "{mode} t={t:.3}: fd_a={fd_a:.4} > {a_lim}");
                assert!(chassis.alpha.abs() <= alpha_lim + 1e-6, "{mode} t={t:.3}: |alpha|={:.4} > {alpha_lim}", chassis.alpha.abs());
                assert!(fd_alpha <= alpha_lim + 1e-3, "{mode} t={t:.3}: fd_alpha={fd_alpha:.4} > {alpha_lim}");
                if alpha_lim > 0.0 {
                    let fc = (a_norm / a_lim).hypot(chassis.alpha.abs() / alpha_lim);
                    assert!(fc <= 1.0 + 1e-6, "{mode} t={t:.3}: friction_circle={fc:.5} > 1");
                }
                assert!(speed <= v_lim + 1e-3, "{mode} t={t:.3}: speed={speed:.4} > {v_lim}");
                assert!(chassis.x.abs() <= s.x_limit_m + 1e-3, "{mode} t={t:.3}: |x|={:.4} > {}", chassis.x.abs(), s.x_limit_m);
                assert!(chassis.y.abs() <= s.y_limit_m + 1e-3, "{mode} t={t:.3}: |y|={:.4} > {}", chassis.y.abs(), s.y_limit_m);
                let r_now = (s.origin_offset_xyz[0] + chassis.x)
                    .hypot(s.base_distance_m + s.origin_offset_xyz[1] + chassis.y);
                if let Some(r_max) = s.effective_max_distance_m() {
                    assert!(r_now <= r_max + 1e-3, "{mode} t={t:.3}: r={r_now:.4} > {r_max}");
                }
                if mode == "s2_steady_spin" {
                    assert!((chassis.omega - s.s2_spin_rate_rad_s).abs() < 1e-6);
                }

                if t >= steady_start_s + 0.5 {
                    max_a_steady = max_a_steady.max(a_norm);
                }
                max_alpha = max_alpha.max(chassis.alpha.abs());
                max_omega = max_omega.max(chassis.omega.abs());
                max_speed = max_speed.max(speed);
                min_x = min_x.min(chassis.x);
                max_x_pos = max_x_pos.max(chassis.x);
                min_y = min_y.min(chassis.y);
                max_y_pos = max_y_pos.max(chassis.y);
                max_x = max_x.max(chassis.x.abs());
                max_y = max_y.max(chassis.y.abs());
                max_r = max_r.max(r_now);
            }
            assert!(max_x > 0.1 && max_y > 0.1 && max_speed > 0.2, "{mode}: insufficient motion");
            match mode {
                "s1_static_linear" => {
                    assert!(max_x <= 0.56, "s1 max_x={max_x:.4}");
                    assert!(max_a_steady <= 2.1, "s1 max_a_steady={max_a_steady:.4}");
                }
                "s2_steady_spin" => {
                    assert!(max_x <= 0.37, "s2 max_x={max_x:.4}");
                    assert!(max_a_steady <= 1.2, "s2 max_a_steady={max_a_steady:.4}");
                }
                "s4_agile_spin" => {
                    assert!(max_a_steady >= 8.5, "s4 max_a_steady={max_a_steady:.4}");
                    assert!(max_alpha >= 40.0, "s4 max_alpha={max_alpha:.4}");
                    assert!(max_omega >= 18.0, "s4 max_omega={max_omega:.4}");
                    assert!(min_x <= -4.0 && max_x_pos >= 4.0, "s4 x=[{min_x:.3},{max_x_pos:.3}]");
                    assert!(min_y <= -1.6 && max_y_pos >= 1.45, "s4 y=[{min_y:.3},{max_y_pos:.3}]");
                    assert!((6.80..=7.0 + 1e-3).contains(&max_r), "s4 max_r={max_r:.4}");
                }
                _ => {}
            }
        }

        // Verify s4_hidden variant also obeys all dynamic and boundary invariants strictly.
        let mut hidden: ExamScenario = serde_json::from_str("{}").unwrap();
        hidden.mode = "s4_agile_spin".to_string();
        hidden.base_distance_m = 5.0;
        hidden.x_limit_m = 5.0;
        hidden.y_limit_m = 2.0;
        hidden.phase_offset_s = 2.9;
        hidden.initial_spin_rad = 1.1;
        hidden.spin_dir = -1.0;
        hidden.x_scale = 1.04;
        hidden.y_scale = 1.04;
        hidden.s4_spin_scale = 1.05;
        let (v_lim, a_lim, alpha_lim, _) = hidden.chassis_limits();
        let mut chassis = ExamChassisState::new(&hidden);
        for i in 0..20_000 {
            let t = i as f64 * dt;
            let prev_vx = chassis.vx;
            let prev_vy = chassis.vy;
            let prev_omega = chassis.omega;
            chassis.step(&hidden, t, dt);
            let a_norm = chassis.ax.hypot(chassis.ay);
            let speed = chassis.vx.hypot(chassis.vy);
            let fd_a = ((chassis.vx - prev_vx) / dt).hypot((chassis.vy - prev_vy) / dt);
            let fd_alpha = ((chassis.omega - prev_omega) / dt).abs();
            let fc = (a_norm / a_lim).hypot(chassis.alpha.abs() / alpha_lim);
            assert!(a_norm <= a_lim + 1e-6 && fd_a <= a_lim + 1e-3, "s4_hidden t={t:.3}: a={a_norm:.4} fd_a={fd_a:.4}");
            assert!(chassis.alpha.abs() <= alpha_lim + 1e-6 && fd_alpha <= alpha_lim + 1e-3, "s4_hidden t={t:.3}: alpha={:.4} fd_alpha={fd_alpha:.4}", chassis.alpha);
            assert!(fc <= 1.0 + 1e-6, "s4_hidden t={t:.3}: fc={fc:.5}");
            assert!(speed <= v_lim + 1e-3, "s4_hidden t={t:.3}: speed={speed:.4}");
            assert!(chassis.x.abs() <= hidden.x_limit_m + 1e-3 && chassis.y.abs() <= hidden.y_limit_m + 1e-3, "s4_hidden t={t:.3}: x={:.4} y={:.4}", chassis.x, chassis.y);
            let r_now = (hidden.origin_offset_xyz[0] + chassis.x)
                .hypot(hidden.base_distance_m + hidden.origin_offset_xyz[1] + chassis.y);
            assert!(r_now <= 7.0 + 1e-3, "s4_hidden t={t:.3}: r={r_now:.4} > 7.0");
        }
    }

    #[test]
    fn exam_launcher_heat_pool_delay_and_rate_limit() {
        let mut cfg = SimulationConfig::default();
        cfg.projectile.speed = 22.0;
        cfg.projectile.single_shot_heat = 10.0;
        cfg.projectile.shooter_heat_limit = 240.0;
        cfg.projectile.shooter_cooling_value = 40.0;
        cfg.projectile.max_fire_frequency_hz = 20.0;
        cfg.projectile.fire_delay_ms = 30.0;

        let mut launcher = ExamLauncher::from_config(&cfg);
        let dt = 0.004;
        launcher.set_fire_intent(true);

        // t=0.000 accepts request (pending, delay=30 ms)
        assert!(launcher.step(0.0, 1_000_000, dt, true).is_none());
        assert!(launcher.pending_fire);
        assert_eq!(launcher.last_reject_reason, 0);

        // t=0.004..0.028 still pending
        for i in 1..=7 {
            let t = i as f64 * dt;
            assert!(launcher.step(t, 1_000_000 + (t * 1e9) as u64, dt, true).is_none());
            assert_eq!(launcher.last_reject_reason, 1);
        }

        // t=0.032 promotes shot 1 (after 30 ms delay), then rate-limited until t=0.050
        let s1 = launcher.step(0.032, 33_000_000, dt, true).expect("shot 1");
        assert_eq!(s1.shot_id, 1);
        assert!((s1.heat_after - 10.0).abs() < 1e-4);
        assert_eq!(launcher.last_reject_reason, 2);

        // Hold trigger -> shot 2 accepted at t=0.052, fires at t=0.084 (interval=52 ms)
        let mut shot2 = None;
        for i in 9..=25 {
            let t = i as f64 * dt;
            if let Some(s) = launcher.step(t, 1_000_000 + (t * 1e9) as u64, dt, true) {
                shot2 = Some(s);
                break;
            }
        }
        let s2 = shot2.expect("shot 2");
        assert_eq!(s2.shot_id, 2);
        assert!(s2.shot_interval_us >= 50_000);

        // Heat limit rejection: heat + 10 >= 240 blocks new shots
        launcher.pending_fire = false;
        launcher.next_fire_request_s = 0.0;
        launcher.current_heat = 232.0;
        assert!(launcher.step(1.0, 1_001_000_000, dt, true).is_none());
        assert_eq!(launcher.last_reject_reason, 3);

        // allow_new_fire = false during tail stops new requests
        launcher.current_heat = 0.0;
        assert!(launcher.step(2.0, 2_001_000_000, dt, false).is_none());
        assert!(!launcher.pending_fire);
    }
}
