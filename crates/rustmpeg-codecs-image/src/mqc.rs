//! MQ-coder common state and tables - literal port of `libavcodec/mqc.c`.
//!
//! MQ is the arithmetic coder of JPEG 2000 (ISO/IEC 15444-1 Annex C). The
//! probability state machine is a table-driven 47-state automaton; each
//! context stores `2 * state + mps`. The QE/NLPS/NMPS tables below are copied
//! verbatim from the C source (never recomputed).

/// `MQC_CX_UNI` (`mqc.h`).
pub const MQC_CX_UNI: usize = 17;
/// `MQC_CX_RL` (`mqc.h`).
pub const MQC_CX_RL: usize = 18;
/// Number of MQ contexts in `MqcState.cx_states`.
pub const MQC_CONTEXTS: usize = 19;

/// `ff_mqc_qe[2 * 47]`.
pub const FF_MQC_QE: [u16; 94] = [
    0x5601, 0x5601, 0x3401, 0x3401, 0x1801, 0x1801, 0x0ac1, 0x0ac1, 0x0521, 0x0521, 0x0221, 0x0221,
    0x5601, 0x5601, 0x5401, 0x5401, 0x4801, 0x4801, 0x3801, 0x3801, 0x3001, 0x3001, 0x2401, 0x2401,
    0x1c01, 0x1c01, 0x1601, 0x1601, 0x5601, 0x5601, 0x5401, 0x5401, 0x5101, 0x5101, 0x4801, 0x4801,
    0x3801, 0x3801, 0x3401, 0x3401, 0x3001, 0x3001, 0x2801, 0x2801, 0x2401, 0x2401, 0x2201, 0x2201,
    0x1c01, 0x1c01, 0x1801, 0x1801, 0x1601, 0x1601, 0x1401, 0x1401, 0x1201, 0x1201, 0x1101, 0x1101,
    0x0ac1, 0x0ac1, 0x09c1, 0x09c1, 0x08a1, 0x08a1, 0x0521, 0x0521, 0x0441, 0x0441, 0x02a1, 0x02a1,
    0x0221, 0x0221, 0x0141, 0x0141, 0x0111, 0x0111, 0x0085, 0x0085, 0x0049, 0x0049, 0x0025, 0x0025,
    0x0015, 0x0015, 0x0009, 0x0009, 0x0005, 0x0005, 0x0001, 0x0001, 0x5601, 0x5601,
];

/// `ff_mqc_nlps[2 * 47]`.
pub const FF_MQC_NLPS: [u8; 94] = [
    3, 2, 12, 13, 18, 19, 24, 25, 58, 59, 66, 67, 13, 12, 28, 29, 28, 29, 28, 29, 34, 35, 36, 37,
    40, 41, 42, 43, 29, 28, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 92, 93,
];

/// `ff_mqc_nmps[2 * 47]`.
pub const FF_MQC_NMPS: [u8; 94] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 76, 77, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    58, 59, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 90, 91, 92, 93,
];

/// `MqcState` (`mqc.h`) minus the byte-pointer fields, which the safe Rust
/// encoder/decoder keep in their owning buffer structs.
#[derive(Clone, Debug)]
pub struct MqcState {
    pub a: u32,
    pub c: u32,
    pub ct: u32,
    pub cx_states: [u8; MQC_CONTEXTS],
    pub raw: i32,
}

impl Default for MqcState {
    fn default() -> Self {
        Self {
            a: 0,
            c: 0,
            ct: 0,
            cx_states: [0; MQC_CONTEXTS],
            raw: 0,
        }
    }
}

impl MqcState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ff_mqc_init_contexts()`: reset every context to state 0 with MPS 0,
    /// then the three special contexts used by JPEG 2000.
    pub fn init_contexts(&mut self) {
        self.cx_states = [0; MQC_CONTEXTS];
        self.cx_states[MQC_CX_UNI] = 2 * 46;
        self.cx_states[MQC_CX_RL] = 2 * 3;
        self.cx_states[0] = 2 * 4;
    }
}

/// Free-function form of `ff_mqc_init_contexts()`.
pub fn ff_mqc_init_contexts(mqc: &mut MqcState) {
    mqc.init_contexts();
}
