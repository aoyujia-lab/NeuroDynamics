function C = params_main()
%PARAMS_MAIN  Main parameter set for steady_unsteady paper
%
% Usage:
%   C = params_main();

%% ===== Data-related parameters =====
C.data.TR        = 2.0;          % seconds
C.data.FS        = 1/C.data.TR;          % Hz
C.data.nTR       = 290;
C.data.nROI        = 360;
% Code 23 is already absent from the archived 49-record PSC and behavior sets.
C.data.excluded_codes = [4 23 38];

C.data.GSR = 1;

%% ===== Spectral analysis parameters =====
C.psd.method    = 'periodogram';
setting = getenv('STEADY_UNSTEADY_LINEAR_DETREND');
C.psd.linear_detrend = ~strcmp(setting,'0');
C.psd.nfft   = 512;
frequency_step = C.data.FS/C.psd.nfft;
C.psd.freq_range = [round(.01/frequency_step)*frequency_step C.data.FS/2];
C.psd.definition = 'Original: nearest 0.01-Hz bin through Nyquist, excluding Nyquist';
C.ple.fit_range = C.psd.freq_range;
C.ple.low_range = [C.psd.freq_range(1) round(.04/frequency_step)*frequency_step];
C.ple.intrinsic_range = C.ple.low_range;
C.ple.low_label = '0.01-0.04_Hz';
C.ple.fit_exclude_range = [];    % Retain 0.01-0.04 Hz; task-frequency windows stay excluded.
C.ple.high_range = [.0625 .25];

%% ===== Machine learning parameters =====
% All-parcel classifiers and RT hyperparameters are defined in params_figure5.
C.ml = struct();

%% ===== GLM parameters =====
C.glm.totalDuration    = 600;     % seconds
C.glm.numPoints        = 290;     % number of TRs
C.glm.highResFactor    = 100;     % 0.01s resolution
C.glm.pulseWidth       = 1;     % seconds
C.glm.dropTR           = 10;

%% ===== Jansen-Rit model parameters =====
C.jr.dt        = 1e-3;
C.jr.teq       = 60;
C.jr.tmax      = 660;
C.jr.downsamp  = 1;
C.jr.seed      = 1;
C.jr.verbose   = false;
C.jr.returnBurn = false;

% --- Node dynamics ---
C.jr.a_vel  = 100;
C.jr.ad_vel = 50;
C.jr.b_vel  = 50;

C.jr.p      = 2;
C.jr.sigma  = 2;

C.jr.C  = 135;
C.jr.C1 = 1;
C.jr.C2 = 0.8;
C.jr.C3 = 0.25;
C.jr.C4 = 0.25;

C.jr.A      = 3.25;
C.jr.B      = 22;
C.jr.alpha  = 0.5;
C.jr.beta  = 0.25;
% --- Sigmoid ---
C.jr.e0 = 2.5;
C.jr.v0 = 6;
C.jr.r0 = 0.56;
C.jr.r1 = 0.56;
C.jr.r2 = 0.56;

C.jr.stim = 0.25;
C.jr.G = 1;

%% ===== Statistical analysis parameters =====
C.stats.alpha   = 0.05;
C.stats.n_perm  = 10000;
C.stats.multicorrect = 'BH';

end
