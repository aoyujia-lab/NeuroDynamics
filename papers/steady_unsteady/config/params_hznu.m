function R = params_hznu()
% HZNU / Zirui: auditory questions, 52-60 s inter-trial intervals.
R.name = 'HZNU';
P = project_paths();
R.data_dir = project_location('STEADY_UNSTEADY_HZNU_RESIDUALS', ...
    fullfile(P.data.root,'HZNU','roisignals_gsr'));
R.sessions = {'ses-1', 'ses-2'};   % Rest and Run 1 in Zirui_data_process.
% Run 6 only: motion artifact (13) and incomplete 880-volume scan (05).
R.run_qc_exclusions = {'sub-Subject13','ses-7';'sub-Subject05','ses-7'};
R.condition_names = {'Rest', 'Run 1'};
R.signal_field = 'roisignals_GSR';
R.nROI = 360;
R.TR = 1;
main = params_main();
R.nfft = 2048;                    % At least as long as every full task scan.
R.linear_detrend = main.psd.linear_detrend;
R.spectrum_max = 1/(2*R.TR);      % Nominal upper axis limit.
original_df = 1/(R.TR*1024);
R.fit_range = [main.ple.fit_range(1) R.spectrum_max-2*original_df];
R.fit_exclude_range = main.ple.fit_exclude_range;
R.low_label = main.ple.low_label;
R.low_range = [];                 % HZNU: only the task-frequency deviation is tested.
R.high_range = [];
R.peak_frequency = 1/58;
% Center on the 58-second onset interval, with one 2048-point bin per side.
center_bin = round(R.peak_frequency*R.nfft*R.TR);
R.peak_bounds = (center_bin+[-1.5 1.5])/(R.nfft*R.TR);
R.band_keys = {'peak'};
R.deviation_titles = {'~0.0172 Hz'};
R.deviation_filenames = {'D_deviation_peak'};
R.peak_title = 'HZNU: ~0.0172 Hz';
R.matched_names = {'First', 'Middle', 'Last'};
R.n_perm = 10000;
R.seed = 1;
R.atlas = 'Glasser';
R.notes = ['Rest contains 350 stored samples. Run 1 contains 1174. ', ...
    'Use the stored samples for full scans and match to 350 samples in sensitivity analyses. ', ...
    'The 52-60 s fixation follows a 2 s stimulus, giving a 58 s midpoint onset interval. ', ...
    'The PLE fit excludes the task window.'];
end
