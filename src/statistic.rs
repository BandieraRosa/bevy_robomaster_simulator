use bevy::prelude::*;

#[derive(Resource, Default, Reflect)]
#[reflect(Resource)]
pub struct ProjectileStatistics {
    pub launch_count: u32,
    pub accurate_count: u32,
    pub low_vn_rejected_count: u32,
    pub cooldown_rejected_count: u32,
}

impl ProjectileStatistics {
    pub fn increase_launch(&mut self) {
        self.launch_count += 1;
    }

    pub fn increase_accurate(&mut self) {
        self.accurate_count += 1;
    }

    pub fn increase_low_vn_rejected(&mut self) {
        self.low_vn_rejected_count += 1;
    }

    pub fn increase_cooldown_rejected(&mut self) {
        self.cooldown_rejected_count += 1;
    }

    pub fn accurate_pct(&self) -> f32 {
        if self.launch_count == 0 {
            return 0.0;
        }
        (self.accurate_count as f32) / (self.launch_count as f32)
    }
}
