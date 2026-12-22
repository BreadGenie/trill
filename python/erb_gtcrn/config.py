from dataclasses import dataclass

SAMPLE_RATE = 48000
WIN_LEN = 960
HOP_LEN = 480
N_FFT = 1024
N_BINS = N_FFT // 2 + 1
N_LOW_BINS = 96
N_HIGH_BINS = N_BINS - N_LOW_BINS
N_ERB_BANDS = 33
N_FEAT_BINS = N_LOW_BINS + N_ERB_BANDS
N_CPLX_FEAT_DIM = 2 * N_LOW_BINS
FEAT_DIM = 3 * N_FEAT_BINS + N_CPLX_FEAT_DIM
HIDDEN_DIM = 192
DF_TAPS = 5
DF_TAPER_START = 80
DF_TAPER_DENOM = 17.0


@dataclass(frozen=True)
class ModelConfig:
    sample_rate: int = SAMPLE_RATE
    win_len: int = WIN_LEN
    hop_len: int = HOP_LEN
    n_fft: int = N_FFT
    n_low_bins: int = N_LOW_BINS
    n_erb_bands: int = N_ERB_BANDS
    hidden: int = HIDDEN_DIM
    df_taps: int = DF_TAPS
    df_max_norm: float = 1.5
    pf_beta: float = 0.6
    use_postfilter: bool = True
    erb_min_gain: float = 0.002
    power_exp: float = 0.5
    eps: float = 1e-8
    band_ema_alpha: float = 0.98
    band_fast_alpha: float = 0.80
    noise_alpha_down: float = 0.85
    noise_alpha_up: float = 0.996
    band_attack_floor: float = 0.25
    cplx_clamp: float = 6.0
    spp_attack_prev: float = 0.5
    spp_release_prev: float = 0.88

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def n_high_bins(self) -> int:
        return self.n_bins - self.n_low_bins

    @property
    def n_feat_bins(self) -> int:
        return self.n_low_bins + self.n_erb_bands

    @property
    def feat_dim(self) -> int:
        return 3 * self.n_feat_bins + 2 * self.n_low_bins

    @property
    def df_out_dim(self) -> int:
        return self.n_low_bins * self.df_taps * 2

    @property
    def frames_per_sec(self) -> float:
        return self.sample_rate / self.hop_len
