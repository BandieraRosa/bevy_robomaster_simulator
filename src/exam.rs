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

/// Canonical rotation from Bevy world (X right, Y up, -Z forward) to ROS FLU (X forward, Y left, Z up).
/// Identical to `talos::plugin::M_ALIGN_MAT3`, with det = +1.
pub const M_BEVY_TO_FLU: Mat3 = Mat3::from_cols(
    Vec3::new(0.0, -1.0, 0.0), // Bevy +X (right) -> FLU -Y
    Vec3::new(0.0, 0.0, 1.0),  // Bevy +Y (up)    -> FLU +Z
    Vec3::new(-1.0, 0.0, 0.0), // Bevy +Z (back)  -> FLU -X
);

pub const TRUTH_HEADER: &str = concat!(
    "sim_time_us\t",
    "cam_x\tcam_y\tcam_z\t",
    "cam_r00\tcam_r01\tcam_r02\tcam_r10\tcam_r11\tcam_r12\tcam_r20\tcam_r21\tcam_r22\t",
    "veh_x\tveh_y\tveh_z\t",
    "veh_r00\tveh_r01\tveh_r02\tveh_r10\tveh_r11\tveh_r12\tveh_r20\tveh_r21\tveh_r22\t",
    "vel_x\tvel_y\tvel_z\tomega_z\n"
);

#[inline]
pub fn bevy_vec_to_flu(v: Vec3) -> Vec3 {
    Vec3::new(-v.z, -v.x, v.y)
}

#[inline]
pub fn flu_vec_to_bevy(v: Vec3) -> Vec3 {
    Vec3::new(-v.y, v.z, -v.x)
}

#[inline]
pub fn bevy_rot_to_flu_mat3(q: Quat) -> Mat3 {
    M_BEVY_TO_FLU * Mat3::from_quat(q) * M_BEVY_TO_FLU.transpose()
}

#[inline]
pub fn aim_vec_to_bevy(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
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
    pub y_min_m: Option<f64>,
    pub y_max_m: Option<f64>,
    pub max_distance_m: Option<f64>,
    pub static_duration_s: f64,
    pub ramp_duration_s: f64,
    pub max_speed_mps: Option<f64>,
    pub max_accel_mps2: Option<f64>,
    pub max_spin_rate_rad_s: Option<f64>,
    pub max_angular_accel_radps2: Option<f64>,
    pub actuator_tau_s: Option<f64>,
}

impl Default for ExamScenario {
    fn default() -> Self {
        Self {
            id: "s1_default".to_string(),
            mode: "s1_staged_const_trans".to_string(),
            duration_s: 25.0,
            base_distance_m: 3.0,
            origin_offset_xyz: [0.0; 3],
            phase_offset_s: 0.0,
            initial_spin_rad: 0.0,
            spin_dir: 1.0,
            x_scale: 1.0,
            y_scale: 1.0,
            x_limit_m: 4.0,
            y_limit_m: 2.0,
            y_min_m: None,
            y_max_m: None,
            max_distance_m: None,
            static_duration_s: 5.0,
            ramp_duration_s: 0.7,
            max_speed_mps: None,
            max_accel_mps2: None,
            max_spin_rate_rad_s: None,
            max_angular_accel_radps2: None,
            actuator_tau_s: None,
        }
    }
}

impl ExamScenario {
    #[inline]
    pub fn y_bounds(&self) -> (f64, f64) {
        (
            self.y_min_m.unwrap_or(-self.y_limit_m),
            self.y_max_m.unwrap_or(self.y_limit_m),
        )
    }

    /// Returns `(max_speed_mps, max_accel_mps2, max_spin_rate_rad_s, max_angular_accel_radps2, actuator_tau_s)`.
    pub fn chassis_limits(&self) -> (f64, f64, f64, f64, f64) {
        const G: f64 = 9.81;
        let (v, a, w, alpha, tau) = match self.mode.as_str() {
            "s1_staged_const_trans" => (5.0, 0.7 * G, 0.0, 0.0, 0.025),
            "s2_free_var_trans" => (5.0, G, 0.0, 0.0, 0.025),
            "s3_origin_stepped_spin" => (0.0, 0.0, 16.0, 16.0, 0.025),
            "s4_origin_var_spin" => (0.0, 0.0, 20.0, 20.0, 0.025),
            "s5_const_trans_const_spin" => (5.0, 0.7 * G, 16.0, 16.0, 0.025),
            "s6_var_trans_var_spin" => (5.0, G, 20.0, 20.0, 0.025),
            other => panic!("Unsupported exam scenario mode: {other}"),
        };
        (
            self.max_speed_mps.unwrap_or(v).max(0.0),
            self.max_accel_mps2.unwrap_or(a).max(0.0),
            self.max_spin_rate_rad_s.unwrap_or(w).max(0.0),
            self.max_angular_accel_radps2.unwrap_or(alpha).max(0.0),
            self.actuator_tau_s.unwrap_or(tau).max(1e-4),
        )
    }

    pub fn effective_max_distance_m(&self) -> Option<f64> {
        self.max_distance_m.filter(|v| v.is_finite() && *v > 0.0)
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

    pub fn initial_target_pos_bevy(&self) -> Vec3 {
        aim_vec_to_bevy(ExamChassisState::new(&self.scenario).pos_aim(&self.scenario))
    }
}

const S1_FREE_WPS_PUB: [(f64, f64); 7] = [
    (-3.85, 2.85),
    (3.85, 2.80),
    (3.85, -0.85),
    (-3.85, -0.85),
    (0.0, 2.85),
    (3.85, 0.50),
    (-3.85, 1.50),
];
const S1_FREE_WPS_HID: [(f64, f64); 7] = [
    (3.85, -0.85),
    (-3.85, 2.85),
    (3.85, 2.80),
    (-3.85, -0.85),
    (0.0, 2.85),
    (-3.85, 0.50),
    (3.85, 1.50),
];
const S5_WPS_PUB: [(f64, f64); 9] = [
    (-3.85, 2.85),
    (3.85, 2.85),
    (3.85, -0.85),
    (-3.85, -0.85),
    (0.0, 2.85),
    (3.85, 0.40),
    (-3.85, 1.80),
    (3.85, -0.85),
    (-3.85, 2.85),
];
const S5_WPS_HID: [(f64, f64); 9] = [
    (3.85, -0.85),
    (-3.85, -0.85),
    (-3.85, 2.85),
    (3.85, 2.85),
    (0.0, -0.85),
    (-3.85, 1.60),
    (3.85, 2.85),
    (-3.85, -0.85),
    (3.85, 1.00),
];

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
#[allow(clippy::too_many_arguments)]
fn trap_vel_cmd(
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    tx: f64,
    ty: f64,
    v_cruise: f64,
    a_lim: f64,
    tau: f64,
) -> (f64, f64) {
    let dx = tx - x;
    let dy = ty - y;
    let dist = dx.hypot(dy);
    let (mut ax, mut ay) = if dist < 1e-4 {
        (-18.0 * vx, -18.0 * vy)
    } else {
        let a_brk = 0.78 * a_lim;
        let v_allow = -a_brk * tau + ((a_brk * tau).powi(2) + 2.0 * a_brk * dist).sqrt();
        let v_des = v_cruise.min(v_allow);
        let (ux, uy) = (dx / dist, dy / dist);
        (18.0 * (ux * v_des - vx), 18.0 * (uy * v_des - vy))
    };
    let n = ax.hypot(ay);
    if n > a_lim && n > 1e-9 {
        let s = a_lim / n;
        ax *= s;
        ay *= s;
    }
    (ax, ay)
}

#[inline]
fn omega_ramp_cmd(omega: f64, alpha: f64, w_tgt: f64, al_lim: f64, tau: f64) -> f64 {
    if al_lim <= 0.0 {
        return 0.0;
    }
    ((w_tgt - (omega + alpha * tau)) / (1.5 * tau)).clamp(-al_lim, al_lim)
}

#[inline]
fn var_trans_ref(cfg: &ExamScenario, t: f64) -> ((f64, f64, f64), (f64, f64, f64)) {
    let (s, ds, d2s) = smoothstep_derivs(t, cfg.ramp_duration_s.max(0.7));
    let ts = t + cfg.phase_offset_s;
    let (y_min, y_max) = cfg.y_bounds();
    let y_center = 0.5 * (y_min + y_max);
    let (wx1, wx2) = (2.0 * PI / 5.4, 2.0 * PI / 2.35);
    let (wy1, wy2) = (2.0 * PI / 4.3, 2.0 * PI / 1.95);

    let px_raw = cfg.x_scale * (2.85 * (wx1 * ts).sin() + 1.05 * (wx2 * ts + 0.65).sin());
    let vx_raw = cfg.x_scale * (2.85 * wx1 * (wx1 * ts).cos() + 1.05 * wx2 * (wx2 * ts + 0.65).cos());
    let ax_raw = cfg.x_scale
        * (-2.85 * wx1 * wx1 * (wx1 * ts).sin() - 1.05 * wx2 * wx2 * (wx2 * ts + 0.65).sin());

    let py_raw = y_center + cfg.y_scale * (1.38 * (wy1 * ts + 0.4).sin() + 0.52 * (wy2 * ts + 1.3).sin());
    let vy_raw = cfg.y_scale * (1.38 * wy1 * (wy1 * ts + 0.4).cos() + 0.52 * wy2 * (wy2 * ts + 1.3).cos());
    let ay_raw = cfg.y_scale
        * (-1.38 * wy1 * wy1 * (wy1 * ts + 0.4).sin() - 0.52 * wy2 * wy2 * (wy2 * ts + 1.3).sin());

    (
        (
            (s * px_raw).clamp(-cfg.x_limit_m, cfg.x_limit_m),
            ds * px_raw + s * vx_raw,
            d2s * px_raw + 2.0 * ds * vx_raw + s * ax_raw,
        ),
        (
            (s * py_raw).clamp(y_min, y_max),
            ds * py_raw + s * vy_raw,
            d2s * py_raw + 2.0 * ds * vy_raw + s * ay_raw,
        ),
    )
}

#[inline]
fn var_spin_ref(cfg: &ExamScenario, t: f64) -> (f64, f64) {
    let ts = t + cfg.phase_offset_s;
    let w1 = 2.0 * PI / 12.8;
    let w2 = 4.8 * w1;
    let th1 = w1 * ts + 0.35;
    let th2 = w2 * ts + 0.35;
    // env in [7.5, 20.0] > 0 strictly, so zero crossings match sin(th1) (<= 3 in any 20.8 s window).
    let env = 13.75 + 6.25 * th2.cos();
    let denv = -6.25 * w2 * th2.sin();
    (
        cfg.spin_dir * th1.sin() * env,
        cfg.spin_dir * (w1 * th1.cos() * env + th1.sin() * denv),
    )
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
    pub phase: u8,
    pub phase_t0: f64,
    pub wp_idx: usize,
}

impl ExamChassisState {
    pub fn new(cfg: &ExamScenario) -> Self {
        let omega = match cfg.mode.as_str() {
            "s3_origin_stepped_spin" => cfg.spin_dir * 1.0,
            "s4_origin_var_spin" | "s6_var_trans_var_spin" => var_spin_ref(cfg, 0.0).0,
            "s5_const_trans_const_spin" => cfg.spin_dir * 16.0,
            _ => 0.0,
        };
        Self {
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            ax: 0.0,
            ay: 0.0,
            yaw: cfg.initial_spin_rad,
            omega,
            alpha: 0.0,
            phase: 0,
            phase_t0: 0.0,
            wp_idx: 0,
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

        let (v_max, a_max, w_max, alpha_max, tau) = cfg.chassis_limits();
        let (y_min, y_max) = cfg.y_bounds();
        let flip = cfg.x_scale < 0.0 || cfg.spin_dir < 0.0;

        let mut x_lim_active = cfg.x_limit_m;
        let mut al_lim = alpha_max;
        let mut apply_w_cap = false;
        let mut fixed_origin = false;
        let (mut a_cmd_x, mut a_cmd_y, mut alpha_cmd);

        match cfg.mode.as_str() {
            "s1_staged_const_trans" => {
                if self.phase == 0 && t >= cfg.static_duration_s {
                    self.phase = 1;
                    self.phase_t0 = t;
                    self.wp_idx = 0;
                } else if self.phase == 1 && t - self.phase_t0 >= 5.0 {
                    self.phase = 2;
                    self.phase_t0 = t;
                } else if self.phase == 2
                    && self.x.hypot(self.y) < 0.02
                    && self.vx.hypot(self.vy) < 0.05
                {
                    self.phase = 3;
                    self.phase_t0 = t;
                    self.wp_idx = 0;
                } else if self.phase == 3 && t - self.phase_t0 >= 5.0 {
                    self.phase = 4;
                    self.phase_t0 = t;
                    self.wp_idx = 0;
                }

                match self.phase {
                    0 => {
                        self.x = 0.0;
                        self.y = 0.0;
                        self.vx = 0.0;
                        self.vy = 0.0;
                        self.ax = 0.0;
                        self.ay = 0.0;
                        self.omega = 0.0;
                        self.alpha = 0.0;
                        return;
                    }
                    1 => {
                        x_lim_active = 3.0_f64.min(cfg.x_limit_m);
                        let lr_wps = if flip {
                            [(2.92, 0.0), (-2.92, 0.0)]
                        } else {
                            [(-2.92, 0.0), (2.92, 0.0)]
                        };
                        let (mut tx, mut ty) = lr_wps[self.wp_idx % 2];
                        if (tx - self.x).hypot(ty - self.y) < 0.12 {
                            self.wp_idx += 1;
                            (tx, ty) = lr_wps[self.wp_idx % 2];
                        }
                        (a_cmd_x, a_cmd_y) =
                            trap_vel_cmd(self.x, self.y, self.vx, self.vy, tx, ty, v_max, a_max, tau);
                        alpha_cmd = 0.0;
                    }
                    2 => {
                        x_lim_active = 3.0_f64.min(cfg.x_limit_m);
                        (a_cmd_x, a_cmd_y) =
                            trap_vel_cmd(self.x, self.y, self.vx, self.vy, 0.0, 0.0, v_max, a_max, tau);
                        alpha_cmd = 0.0;
                    }
                    3 => {
                        let y_hi = (y_max - 0.08).max(0.0);
                        let y_lo = (y_min + 0.08).min(0.0);
                        let fb_wps = if flip {
                            [(0.0, y_lo), (0.0, y_hi)]
                        } else {
                            [(0.0, y_hi), (0.0, y_lo)]
                        };
                        let (mut tx, mut ty) = fb_wps[self.wp_idx % 2];
                        if (tx - self.x).hypot(ty - self.y) < 0.12 {
                            self.wp_idx += 1;
                            (tx, ty) = fb_wps[self.wp_idx % 2];
                        }
                        (a_cmd_x, a_cmd_y) =
                            trap_vel_cmd(self.x, self.y, self.vx, self.vy, tx, ty, v_max, a_max, tau);
                        alpha_cmd = 0.0;
                    }
                    _ => {
                        let wps = if flip { &S1_FREE_WPS_HID } else { &S1_FREE_WPS_PUB };
                        let (mut tx, mut ty) = wps[self.wp_idx % wps.len()];
                        if (tx - self.x).hypot(ty - self.y) < 0.25 {
                            self.wp_idx += 1;
                            (tx, ty) = wps[self.wp_idx % wps.len()];
                        }
                        (a_cmd_x, a_cmd_y) =
                            trap_vel_cmd(self.x, self.y, self.vx, self.vy, tx, ty, v_max, a_max, tau);
                        alpha_cmd = 0.0;
                    }
                }
            }
            "s2_free_var_trans" => {
                let ((xr, vxr, axr), (yr, vyr, ayr)) = var_trans_ref(cfg, t);
                a_cmd_x = axr + 12.0 * (vxr - self.vx) + 36.0 * (xr - self.x);
                a_cmd_y = ayr + 12.0 * (vyr - self.vy) + 36.0 * (yr - self.y);
                alpha_cmd = 0.0;
            }
            "s3_origin_stepped_spin" => {
                fixed_origin = true;
                let (w_tgt, stage_al): (f64, f64) = if t < 5.0 {
                    (1.0, 4.0)
                } else if t < 10.0 {
                    (4.0, 4.0)
                } else if t < 15.0 {
                    (8.0, 8.0)
                } else {
                    (16.0, 16.0)
                };
                al_lim = stage_al.min(alpha_max);
                a_cmd_x = 0.0;
                a_cmd_y = 0.0;
                alpha_cmd = omega_ramp_cmd(self.omega, self.alpha, cfg.spin_dir * w_tgt, al_lim, tau);
            }
            "s4_origin_var_spin" => {
                fixed_origin = true;
                apply_w_cap = true;
                let (wr, alr) = var_spin_ref(cfg, t);
                a_cmd_x = 0.0;
                a_cmd_y = 0.0;
                alpha_cmd = alr + 8.0 * (wr - self.omega);
            }
            "s5_const_trans_const_spin" => {
                let wps = if flip { &S5_WPS_HID } else { &S5_WPS_PUB };
                let (mut tx, mut ty) = wps[self.wp_idx % wps.len()];
                if (tx - self.x).hypot(ty - self.y) < 0.25 {
                    self.wp_idx += 1;
                    (tx, ty) = wps[self.wp_idx % wps.len()];
                }
                (a_cmd_x, a_cmd_y) =
                    trap_vel_cmd(self.x, self.y, self.vx, self.vy, tx, ty, v_max, a_max, tau);
                let (t_r1, t_r2) = if flip { (5.5, 12.5) } else { (6.5, 13.5) };
                let sgn = if t < t_r1 || t >= t_r2 { 1.0 } else { -1.0 };
                alpha_cmd = omega_ramp_cmd(self.omega, self.alpha, cfg.spin_dir * sgn * w_max, al_lim, tau);
            }
            "s6_var_trans_var_spin" => {
                apply_w_cap = true;
                let ((xr, vxr, axr), (yr, vyr, ayr)) = var_trans_ref(cfg, t);
                let (wr, alr) = var_spin_ref(cfg, t);
                a_cmd_x = axr + 12.0 * (vxr - self.vx) + 36.0 * (xr - self.x);
                a_cmd_y = ayr + 12.0 * (vyr - self.vy) + 36.0 * (yr - self.y);
                alpha_cmd = alr + 8.0 * (wr - self.omega);
            }
            other => panic!("Unsupported exam scenario mode: {other}"),
        }

        if !fixed_origin {
            // Soft lookahead braking accounting for actuator lag and friction-circle headroom.
            let brake_a = (0.48 * a_max).max(1e-3);
            let p_stop_x = self.x + self.vx * self.vx.abs() / (2.0 * brake_a) + 2.0 * self.vx * tau;
            let p_stop_y = self.y + self.vy * self.vy.abs() / (2.0 * brake_a) + 2.0 * self.vy * tau;
            let brake_x = (p_stop_x > x_lim_active && self.vx > 0.0)
                || (p_stop_x < -x_lim_active && self.vx < 0.0);
            let brake_y =
                (p_stop_y > y_max && self.vy > 0.0) || (p_stop_y < y_min && self.vy < 0.0);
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
                if al_lim > 0.0 {
                    alpha_cmd = alpha_cmd.clamp(-0.35 * al_lim, 0.35 * al_lim);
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
                        if al_lim > 0.0 {
                            alpha_cmd = alpha_cmd.clamp(-0.35 * al_lim, 0.35 * al_lim);
                        }
                    }
                }
            }

            // Lag-aware speed cap: cancel outward radial acceleration before actuator lag breaches v_max.
            if v_max > 0.0 {
                let v_norm = self.vx.hypot(self.vy);
                if v_norm > 1e-9 {
                    let (ux, uy) = (self.vx / v_norm, self.vy / v_norm);
                    let a_rad = ux * self.ax + uy * self.ay;
                    let v_lag = v_norm + a_rad.max(0.0) * tau;
                    let v_soft = (v_max - 0.015).max(0.05);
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
            }
        }

        // Lag-aware omega cap (for variable-spin modes so |omega| never overshoots w_max).
        if apply_w_cap && w_max > 0.0 && self.omega.abs() > 1e-9 {
            let ws = self.omega.signum();
            let w_lag = self.omega.abs() + (ws * self.alpha).max(0.0) * tau;
            let w_soft = (w_max - 0.04).max(0.1);
            if w_lag > w_soft {
                let al_rad_cap = (2.0 * (w_soft - w_lag) / tau).max(-al_lim);
                if ws * alpha_cmd > al_rad_cap {
                    alpha_cmd = ws * al_rad_cap;
                }
            }
        }

        // Generalized friction-circle coupling: (||a|| / a_max)^2 + (|alpha| / al_lim)^2 <= 1.
        if fixed_origin {
            a_cmd_x = 0.0;
            a_cmd_y = 0.0;
            alpha_cmd = alpha_cmd.clamp(-al_lim, al_lim);
        } else if al_lim > 1e-6 {
            let combined = (a_cmd_x.hypot(a_cmd_y) / a_max).hypot(alpha_cmd.abs() / al_lim);
            if combined > 1.0 {
                let s = 1.0 / combined;
                a_cmd_x *= s;
                a_cmd_y *= s;
                alpha_cmd *= s;
            }
        } else {
            let lin_norm = a_cmd_x.hypot(a_cmd_y);
            if lin_norm > a_max && lin_norm > 1e-9 {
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
    pub current_vel_flu: Vec3,
    pub current_omega_z: f64,
    pub meta_written: bool,
    pub last_written_us: Option<u64>,
    pub finished: bool,
    pub start_rendered_frames: u64,
    pub start_published_frames: u64,
    pub cmd_count: u64,
    pub nonfinite_cmds: u64,
    pub last_measured_pub_seq: u64,
    pub cmd_latencies_us: Vec<u32>,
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
            current_vel_flu: Vec3::ZERO,
            current_omega_z: 0.0,
            meta_written: false,
            last_written_us: None,
            finished: false,
            start_rendered_frames: 0,
            start_published_frames: 0,
            cmd_count: 0,
            nonfinite_cmds: 0,
            last_measured_pub_seq: 0,
            cmd_latencies_us: Vec::new(),
            truth_writer,
            events_writer,
            rows_since_flush: 0,
        }
    }

    pub fn record_gimbal_cmd(&mut self, all_finite: bool, pub_seq: u64, pub_us: u64, now_us: u64) {
        if !self.started || self.finished {
            return;
        }
        if !all_finite {
            self.nonfinite_cmds += 1;
            return;
        }
        self.cmd_count += 1;
        if pub_seq > 0 && pub_seq != self.last_measured_pub_seq {
            self.last_measured_pub_seq = pub_seq;
            if now_us >= pub_us {
                self.cmd_latencies_us
                    .push((now_us - pub_us).min(u32::MAX as u64) as u32);
            }
        }
    }

    pub fn latency_percentiles_ms(&self) -> (Option<f64>, Option<f64>) {
        if self.cmd_latencies_us.is_empty() {
            return (None, None);
        }
        let mut sorted = self.cmd_latencies_us.clone();
        sorted.sort_unstable();
        let pct = |p: f64| -> f64 {
            let idx = p * (sorted.len() - 1) as f64;
            let lo = idx.floor() as usize;
            let hi = idx.ceil() as usize;
            let val = if lo == hi {
                sorted[lo] as f64
            } else {
                sorted[lo] as f64 + (idx - lo as f64) * (sorted[hi] as f64 - sorted[lo] as f64)
            };
            val / 1000.0
        };
        (Some(pct(0.5)), Some(pct(0.95)))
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
    rendered_frames: u64,
    published_frames: u64,
    cmd_count: u64,
    nonfinite_cmds: u64,
    cmd_lat_p50_ms: Option<f64>,
    cmd_lat_p95_ms: Option<f64>,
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

/// Computes `(center, normal, u_axis, v_axis, [TL, BL, BR, TR])` in ROS FLU vehicle-local frame.
fn order_plate_local_flu(name: String, pts_flu: [Vec3; 4]) -> TruthPlateLocal {
    let center = (pts_flu[0] + pts_flu[1] + pts_flu[2] + pts_flu[3]) * 0.25;
    let mut normal = (pts_flu[1] - pts_flu[0]).cross(pts_flu[2] - pts_flu[0]);
    if normal.length_squared() < 1e-10 {
        normal = (pts_flu[2] - pts_flu[0]).cross(pts_flu[3] - pts_flu[0]);
    }
    normal = normal.normalize_or_zero();
    let radial_xy = Vec3::new(center.x, center.y, 0.0);
    if normal.dot(radial_xy) < 0.0 {
        normal = -normal;
    }
    // Looking into the outward normal from outside: viewer's right = Z x normal, viewer's up = normal x u.
    let u_axis = Vec3::Z.cross(normal).normalize_or_zero();
    let v_axis = normal.cross(u_axis).normalize_or_zero();

    let mut tl = pts_flu[0];
    let mut bl = pts_flu[0];
    let mut br = pts_flu[0];
    let mut tr = pts_flu[0];
    for p in pts_flu {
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
    #[cfg(feature = "talos")] talos_timing: Option<Res<crate::talos::capture::TalosTimingTracker>>,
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
            #[cfg(feature = "talos")]
            if let Some(timing) = talos_timing.as_deref() {
                runtime.start_rendered_frames = timing.rendered_frames();
                runtime.start_published_frames = timing.published_frames();
            }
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
            runtime.current_vel_flu =
                Vec3::new(runtime.chassis.vy as f32, -runtime.chassis.vx as f32, 0.0);
            runtime.current_omega_z = runtime.chassis.omega;
        }
    } else if !runtime.started {
        runtime.current_vel_flu = Vec3::ZERO;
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
            let pts_flu = marker_data.0.map(|v| {
                let p_world_bevy = marker_global.transform_point(v);
                let p_local_bevy = inv_target.transform_point3(p_world_bevy);
                bevy_vec_to_flu(p_local_bevy)
            });
            plates.push(order_plate_local_flu(armor.name.clone(), pts_flu));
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
                    coordinate_frame: "ros_flu_forward_left_up",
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
            let cam_pos = bevy_vec_to_flu(cam_global.translation());
            let cam_rot = mat3_row_major(bevy_rot_to_flu_mat3(cam_global.rotation()));
            let veh_pos = bevy_vec_to_flu(target_global.translation());
            let veh_rot = mat3_row_major(bevy_rot_to_flu_mat3(target_global.rotation()));
            let vel = runtime.current_vel_flu;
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
        runtime.log_launch_event(shot, bevy_vec_to_flu(pos_bevy), bevy_vec_to_flu(dir_bevy));
    }
}

pub fn exam_finalize_if_finished(
    cfg: Res<ExamConfig>,
    stats: Res<ProjectileStatistics>,
    mut runtime: ResMut<ExamRuntime>,
    #[cfg(feature = "talos")] talos_timing: Option<Res<crate::talos::capture::TalosTimingTracker>>,
    mut app_exit: MessageWriter<AppExit>,
) {
    if !runtime.started || runtime.finished || runtime.sim_s < cfg.duration_s + cfg.tail_s {
        return;
    }
    runtime.flush_all();
    #[cfg(feature = "talos")]
    let (rendered_frames, published_frames) = {
        let cur_rendered = talos_timing
            .as_deref()
            .map(|t| t.rendered_frames())
            .unwrap_or(runtime.start_rendered_frames);
        let cur_published = talos_timing
            .as_deref()
            .map(|t| t.published_frames())
            .unwrap_or(runtime.start_published_frames);
        (
            cur_rendered.saturating_sub(runtime.start_rendered_frames),
            cur_published.saturating_sub(runtime.start_published_frames),
        )
    };
    #[cfg(not(feature = "talos"))]
    let (rendered_frames, published_frames) = (0u64, 0u64);
    let (cmd_lat_p50_ms, cmd_lat_p95_ms) = runtime.latency_percentiles_ms();
    if let Some(truth_path) = &cfg.truth_path {
        let sp = stats_path_for(truth_path);
        let stats_json = serde_json::to_string_pretty(&BevyStatsFile {
            launches: stats.launch_count,
            accurate_hits: stats.accurate_count,
            low_vn_rejected: stats.low_vn_rejected_count,
            cooldown_rejected: stats.cooldown_rejected_count,
            rendered_frames,
            published_frames,
            cmd_count: runtime.cmd_count,
            nonfinite_cmds: runtime.nonfinite_cmds,
            cmd_lat_p50_ms,
            cmd_lat_p95_ms,
        })
        .expect("failed to serialize bevy stats");
        let _ = fs::write(&sp, stats_json + "\n");
    }
    info!(
        "[exam-bevy] finished scenario={} sim_s={:.3} bevy_launches={} bevy_hits={} low_vn_rej={} cooldown_rej={} rendered={} published={} cmds={} nonfinite={} lat_p95_ms={}",
        cfg.scenario.id,
        runtime.sim_s,
        stats.launch_count,
        stats.accurate_count,
        stats.low_vn_rejected_count,
        stats.cooldown_rejected_count,
        rendered_frames,
        published_frames,
        runtime.cmd_count,
        runtime.nonfinite_cmds,
        cmd_lat_p95_ms
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "n/a".to_string())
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
    fn bevy_to_flu_equals_talos_align_mat3() {
        assert!(
            mat3_max_diff(M_BEVY_TO_FLU, M_ALIGN_MAT3) < 1e-6,
            "M_BEVY_TO_FLU={M_BEVY_TO_FLU:?} M_ALIGN_MAT3={M_ALIGN_MAT3:?}"
        );
        assert!((M_BEVY_TO_FLU.determinant() - 1.0).abs() < 1e-6);
        let sample = Vec3::new(1.2, -3.4, 5.6);
        assert!(flu_vec_to_bevy(bevy_vec_to_flu(sample)).distance(sample) < 1e-6);
    }

    #[test]
    fn bevy_rot_to_flu_yaw_pitch_signs() {
        let yaw = 0.35_f32;
        let q_yaw = Quat::from_rotation_y(yaw);
        let r_yaw = bevy_rot_to_flu_mat3(q_yaw);
        assert!(mat3_max_diff(r_yaw, Mat3::from_rotation_z(yaw)) < 1e-6);
        let fwd_yaw = r_yaw.col(0);
        assert!((fwd_yaw.y.atan2(fwd_yaw.x) - yaw).abs() < 1e-6);

        let elev = 0.22_f32;
        let q_elev = Quat::from_rotation_x(elev);
        let r_elev = bevy_rot_to_flu_mat3(q_elev);
        assert!(mat3_max_diff(r_elev, Mat3::from_rotation_y(-elev)) < 1e-6);
        let fwd_elev = r_elev.col(0);
        assert!((fwd_elev.z.atan2(fwd_elev.x.hypot(fwd_elev.y)) - elev).abs() < 1e-6);

        // Verify row-major serialization matches entry-by-entry
        let r_comb = bevy_rot_to_flu_mat3(q_yaw * q_elev);
        let rm = mat3_row_major(r_comb);
        assert!((rm[0] - r_comb.col(0).x).abs() < 1e-6);
        assert!((rm[3] - r_comb.col(0).y).abs() < 1e-6);
        assert!((rm[6] - r_comb.col(0).z).abs() < 1e-6);
    }

    #[test]
    fn plate_corner_ordering_is_tl_bl_br_tr() {
        let hw = 0.0675_f32;
        let hh = 0.028_f32;
        let tilt = (15.0_f32).to_radians();
        let mounts = [
            ("front", Vec3::new(-0.205, 0.0, 0.06), 0.0_f32),
            ("right", Vec3::new(0.0, -0.205, 0.11), std::f32::consts::FRAC_PI_2),
            ("back", Vec3::new(0.205, 0.0, 0.06), std::f32::consts::PI),
            ("left", Vec3::new(0.0, 0.205, 0.11), -std::f32::consts::FRAC_PI_2),
        ];
        for (name, pos, yaw) in mounts {
            let r = Mat3::from_rotation_z(yaw) * Mat3::from_rotation_y(tilt);
            // Facing outside normal (-X) from viewer: right = -Y, up = +Z.
            let tl_expected = pos + r * Vec3::new(0.0, hw, hh);
            let bl_expected = pos + r * Vec3::new(0.0, hw, -hh);
            let br_expected = pos + r * Vec3::new(0.0, -hw, -hh);
            let tr_expected = pos + r * Vec3::new(0.0, -hw, hh);
            // Pass scrambled vertex order
            let plate = order_plate_local_flu(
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
    fn s1_to_s6_chassis_dynamics_obey_exam_specs() {
        let dt = 0.001_f64;
        let cases: &[(&str, &str, f64, f64, f64, f64, f64, f64, f64, f64, f64)] = &[
            // (label, mode, dur, phase, init_yaw, spin_dir, x_scale, v_lim, a_lim, w_lim, al_lim)
            ("s1_pub", "s1_staged_const_trans", 25.0, 0.0, 0.0, 1.0, 1.0, 5.0, 0.7 * 9.81, 0.0, 0.0),
            ("s1_hid", "s1_staged_const_trans", 25.0, 0.0, 0.7, -1.0, -1.0, 5.0, 0.7 * 9.81, 0.0, 0.0),
            ("s2_pub", "s2_free_var_trans", 20.0, 0.0, 0.0, 1.0, 1.0, 5.0, 9.81, 0.0, 0.0),
            ("s2_hid", "s2_free_var_trans", 20.0, 2.9, 0.9, 1.0, -1.0, 5.0, 9.81, 0.0, 0.0),
            ("s3_pub", "s3_origin_stepped_spin", 20.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 16.0, 16.0),
            ("s3_hid", "s3_origin_stepped_spin", 20.0, 0.0, 1.2, -1.0, 1.0, 0.0, 0.0, 16.0, 16.0),
            ("s4_pub", "s4_origin_var_spin", 20.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 20.0, 20.0),
            ("s4_hid", "s4_origin_var_spin", 20.0, 2.9, 1.1, -1.0, 1.0, 0.0, 0.0, 20.0, 20.0),
            ("s5_pub", "s5_const_trans_const_spin", 20.0, 0.0, 0.0, 1.0, 1.0, 5.0, 0.7 * 9.81, 16.0, 16.0),
            ("s5_hid", "s5_const_trans_const_spin", 20.0, 0.0, 1.0, -1.0, -1.0, 5.0, 0.7 * 9.81, 16.0, 16.0),
            ("s6_pub", "s6_var_trans_var_spin", 20.0, 0.0, 0.0, 1.0, 1.0, 5.0, 9.81, 20.0, 20.0),
            ("s6_hid", "s6_var_trans_var_spin", 20.0, 2.9, 1.1, -1.0, -1.0, 5.0, 9.81, 20.0, 20.0),
        ];

        for &(label, mode, dur, phase, init_yaw, spin_dir, x_scale, exp_v, exp_a, exp_w, exp_al) in cases {
            let mut s = ExamScenario {
                id: label.to_string(),
                mode: mode.to_string(),
                duration_s: dur,
                base_distance_m: 3.0,
                phase_offset_s: phase,
                initial_spin_rad: init_yaw,
                spin_dir,
                x_scale,
                y_scale: 1.0,
                x_limit_m: 4.0,
                y_min_m: Some(-1.0),
                y_max_m: Some(3.0),
                ..ExamScenario::default()
            };
            let (v_lim, a_lim, w_lim, al_lim, _) = s.chassis_limits();
            assert!((v_lim - exp_v).abs() < 1e-9, "{label}: v_lim={v_lim}");
            assert!((a_lim - exp_a).abs() < 1e-9, "{label}: a_lim={a_lim}");
            assert!((w_lim - exp_w).abs() < 1e-9, "{label}: w_lim={w_lim}");
            assert!((al_lim - exp_al).abs() < 1e-9, "{label}: al_lim={al_lim}");
            s.actuator_tau_s = Some(0.025);

            let mut c = ExamChassisState::new(&s);
            assert_eq!((c.x, c.y, c.vx, c.vy), (0.0, 0.0, 0.0, 0.0), "{label}: origin start");

            let mut min_x = 0.0_f64;
            let mut max_x = 0.0_f64;
            let mut min_yw = 3.0_f64;
            let mut max_yw = 3.0_f64;
            let mut max_v = 0.0_f64;
            let mut max_a = 0.0_f64;
            let mut max_w = c.omega.abs();
            let mut max_al = 0.0_f64;

            let mut s1_lr_max_x = 0.0_f64;
            let mut s1_fb_max_x = 0.0_f64;
            let mut s1_fb_min_yw = 9.0_f64;
            let mut s1_fb_max_yw = -9.0_f64;
            let mut s1_saw_p2_done = false;
            let mut s1_p4_min_x = 0.0_f64;
            let mut s1_p4_max_x = 0.0_f64;
            let mut s1_p4_max_v = 0.0_f64;

            let mut s3_stage_al = [0.0_f64; 4];
            let mut s3_stage_end_w = [0.0_f64; 4];

            let mut prev_sign = if c.omega > 0.05 {
                1
            } else if c.omega < -0.05 {
                -1
            } else {
                0
            };
            let mut reversals = 0usize;

            let steps = ((dur + 0.8) / dt).round() as usize;
            for i in 0..steps {
                let t = i as f64 * dt;
                let (prev_vx, prev_vy, prev_omega) = (c.vx, c.vy, c.omega);
                c.step(&s, t, dt);

                let yw = s.base_distance_m + c.y;
                let speed = c.vx.hypot(c.vy);
                let a_norm = c.ax.hypot(c.ay);
                let fd_a = ((c.vx - prev_vx) / dt).hypot((c.vy - prev_vy) / dt);
                let fd_alpha = ((c.omega - prev_omega) / dt).abs();

                assert!(c.x.abs() <= 4.001, "{label} t={t:.3}: x={:.4}", c.x);
                assert!((2.0 - 1e-3..=6.0 + 1e-3).contains(&yw), "{label} t={t:.3}: yw={yw:.4}");
                if matches!(mode, "s3_origin_stepped_spin" | "s4_origin_var_spin") {
                    assert!(c.x == 0.0 && c.y == 0.0, "{label} t={t:.3}: moved off origin");
                }
                assert!(a_norm <= a_lim + 1e-6, "{label} t={t:.3}: a={a_norm:.4} > {a_lim}");
                assert!(fd_a <= a_lim + 1e-3, "{label} t={t:.3}: fd_a={fd_a:.4} > {a_lim}");
                assert!(c.alpha.abs() <= al_lim + 1e-6, "{label} t={t:.3}: |alpha|={:.4} > {al_lim}", c.alpha.abs());
                assert!(fd_alpha <= al_lim + 1e-3, "{label} t={t:.3}: fd_alpha={fd_alpha:.4} > {al_lim}");
                if a_lim > 0.0 && al_lim > 0.0 {
                    let fc = (a_norm / a_lim).hypot(c.alpha.abs() / al_lim);
                    assert!(fc <= 1.0 + 1e-6, "{label} t={t:.3}: fc={fc:.5}");
                }
                assert!(speed <= v_lim + 1e-3, "{label} t={t:.3}: speed={speed:.4} > {v_lim}");
                assert!(c.omega.abs() <= w_lim + 1e-3, "{label} t={t:.3}: |w|={:.4} > {w_lim}", c.omega.abs());

                if mode == "s1_staged_const_trans" {
                    if t < s.static_duration_s {
                        assert_eq!(
                            (c.x, c.y, c.vx, c.vy, c.omega),
                            (0.0, 0.0, 0.0, 0.0, 0.0),
                            "{label} t={t:.3}: static violated"
                        );
                    }
                    match c.phase {
                        1 => {
                            assert!(c.x.abs() <= 3.001, "{label} LR t={t:.3}: x={:.4}", c.x);
                            s1_lr_max_x = s1_lr_max_x.max(c.x.abs());
                        }
                        3 => {
                            s1_saw_p2_done = true;
                            s1_fb_max_x = s1_fb_max_x.max(c.x.abs());
                            s1_fb_min_yw = s1_fb_min_yw.min(yw);
                            s1_fb_max_yw = s1_fb_max_yw.max(yw);
                        }
                        4 => {
                            s1_p4_min_x = s1_p4_min_x.min(c.x);
                            s1_p4_max_x = s1_p4_max_x.max(c.x);
                            s1_p4_max_v = s1_p4_max_v.max(speed);
                        }
                        _ => {}
                    }
                }
                if mode == "s3_origin_stepped_spin" && t < 20.0 {
                    let st = (t / 5.0).floor().clamp(0.0, 3.0) as usize;
                    s3_stage_al[st] = s3_stage_al[st].max(c.alpha.abs());
                    s3_stage_end_w[st] = c.omega.abs();
                }

                if c.omega > 0.05 && prev_sign < 0 {
                    reversals += 1;
                    prev_sign = 1;
                } else if c.omega < -0.05 && prev_sign > 0 {
                    reversals += 1;
                    prev_sign = -1;
                } else if prev_sign == 0 && c.omega.abs() > 0.05 {
                    prev_sign = if c.omega > 0.0 { 1 } else { -1 };
                }

                min_x = min_x.min(c.x);
                max_x = max_x.max(c.x);
                min_yw = min_yw.min(yw);
                max_yw = max_yw.max(yw);
                max_v = max_v.max(speed);
                max_a = max_a.max(a_norm);
                max_w = max_w.max(c.omega.abs());
                max_al = max_al.max(c.alpha.abs());
            }

            match mode {
                "s1_staged_const_trans" => {
                    assert!(s1_lr_max_x >= 2.75, "{label}: lr_max_x={s1_lr_max_x:.3}");
                    assert!(s1_saw_p2_done, "{label}: never returned to origin for FB phase");
                    assert!(s1_fb_max_x <= 0.05, "{label}: fb_max_x={s1_fb_max_x:.3}");
                    assert!(s1_fb_min_yw <= 2.2 && s1_fb_max_yw >= 5.8, "{label}: fb_yw=[{s1_fb_min_yw:.2},{s1_fb_max_yw:.2}]");
                    assert!(s1_p4_min_x <= -3.5 && s1_p4_max_x >= 3.5, "{label}: p4_x=[{s1_p4_min_x:.2},{s1_p4_max_x:.2}]");
                    assert!(s1_p4_max_v >= 4.9, "{label}: p4_max_v={s1_p4_max_v:.3}");
                    assert_eq!(max_w, 0.0, "{label}: expected zero spin");
                }
                "s2_free_var_trans" => {
                    assert!(min_x <= -3.5 && max_x >= 3.5, "{label}: x=[{min_x:.2},{max_x:.2}]");
                    assert!(min_yw <= 2.25 && max_yw >= 5.75, "{label}: yw=[{min_yw:.2},{max_yw:.2}]");
                    assert!(max_v >= 4.7, "{label}: max_v={max_v:.3}");
                    assert!(max_a >= 9.5, "{label}: max_a={max_a:.3}");
                    assert_eq!(max_w, 0.0, "{label}: expected zero spin");
                }
                "s3_origin_stepped_spin" => {
                    let al_caps = [0.01, 4.001, 8.001, 16.001];
                    let w_exps = [1.0, 4.0, 8.0, 16.0];
                    for st in 0..4 {
                        assert!(s3_stage_al[st] <= al_caps[st], "{label} st={st}: al={:.3}", s3_stage_al[st]);
                        assert!((s3_stage_end_w[st] - w_exps[st]).abs() <= 0.02, "{label} st={st}: w={:.3}", s3_stage_end_w[st]);
                    }
                    assert_eq!(reversals, 0, "{label}: reversals={reversals}");
                }
                "s4_origin_var_spin" => {
                    assert!((18.5..=20.001).contains(&max_w), "{label}: max_w={max_w:.3}");
                    assert!((15.0..=20.001).contains(&max_al), "{label}: max_al={max_al:.3}");
                    assert!((1..=3).contains(&reversals), "{label}: reversals={reversals}");
                }
                "s5_const_trans_const_spin" => {
                    assert!(max_v >= 4.9, "{label}: max_v={max_v:.3}");
                    assert!(max_a >= 6.8, "{label}: max_a={max_a:.3}");
                    assert!((15.95..=16.001).contains(&max_w), "{label}: max_w={max_w:.3}");
                    assert!(max_al >= 15.5, "{label}: max_al={max_al:.3}");
                    assert_eq!(reversals, 2, "{label}: reversals={reversals}");
                }
                "s6_var_trans_var_spin" => {
                    assert!(min_x <= -3.5 && max_x >= 3.5, "{label}: x=[{min_x:.2},{max_x:.2}]");
                    assert!(min_yw <= 2.25 && max_yw >= 5.75, "{label}: yw=[{min_yw:.2},{max_yw:.2}]");
                    assert!(max_v >= 4.7, "{label}: max_v={max_v:.3}");
                    assert!(max_a >= 9.5, "{label}: max_a={max_a:.3}");
                    assert!((18.5..=20.001).contains(&max_w), "{label}: max_w={max_w:.3}");
                    assert!((17.0..=20.001).contains(&max_al), "{label}: max_al={max_al:.3}");
                    assert!((1..=3).contains(&reversals), "{label}: reversals={reversals}");
                }
                _ => unreachable!(),
            }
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

    #[test]
    fn exam_runtime_tracks_nonfinite_and_deduped_cmd_latency() {
        let cfg = ExamConfig {
            scenario: ExamScenario::default(),
            duration_s: 5.0,
            tail_s: 0.5,
            truth_path: None,
        };
        let mut rt = ExamRuntime::new(&cfg);
        assert_eq!(rt.latency_percentiles_ms(), (None, None));

        // Ignored before started.
        rt.record_gimbal_cmd(false, 1, 1000, 2000);
        rt.record_gimbal_cmd(true, 1, 1000, 2000);
        assert_eq!(rt.cmd_count, 0);
        assert_eq!(rt.nonfinite_cmds, 0);

        rt.started = true;
        // Non-finite command counted separately and does not pollute latency samples.
        rt.record_gimbal_cmd(false, 1, 1000, 2000);
        assert_eq!(rt.nonfinite_cmds, 1);
        assert_eq!(rt.cmd_count, 0);
        assert!(rt.cmd_latencies_us.is_empty());

        // Deduplicated per published frame sequence (first command wins).
        rt.record_gimbal_cmd(true, 1, 1000, 3000); // 2.0 ms
        rt.record_gimbal_cmd(true, 1, 1000, 9000); // ignored duplicate frame
        rt.record_gimbal_cmd(true, 2, 5000, 9000); // 4.0 ms
        rt.record_gimbal_cmd(true, 3, 10000, 16000); // 6.0 ms
        rt.record_gimbal_cmd(true, 4, 20000, 28000); // 8.0 ms
        rt.record_gimbal_cmd(true, 5, 30000, 40000); // 10.0 ms
        assert_eq!(rt.cmd_count, 6);
        assert_eq!(rt.cmd_latencies_us.len(), 5);

        let (p50, p95) = rt.latency_percentiles_ms();
        assert!((p50.unwrap() - 6.0).abs() < 1e-9, "p50={p50:?}");
        assert!((p95.unwrap() - 9.6).abs() < 1e-9, "p95={p95:?}");

        // Ignored after finished.
        rt.finished = true;
        rt.record_gimbal_cmd(false, 6, 40000, 41000);
        assert_eq!(rt.nonfinite_cmds, 1);
    }
}
