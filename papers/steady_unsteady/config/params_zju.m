function R = params_zju()
% ZJU / Song: 10 s baseline + 10 s stimulation, fundamental frequency 0.05 Hz.
R.name = 'ZJU';
P = project_paths();
R.data_dir = project_location('STEADY_UNSTEADY_ZJU_RESIDUALS', ...
    fullfile(P.data.root,'ZJU','Results/ROIsignals'));
R.sessions = {'ses-1', 'ses-2'};
R.condition_names = {'Rest', 'Task'};
R.signal_field = 'roisignals_GSR';
R.nROI = 246;
R.TR = 2;
main = params_main();
R.nfft = main.psd.nfft * main.data.TR/R.TR; % 512: same Hz/bin as UESTC.
R.spectrum_max = main.psd.freq_range(2);
delta_f = 1/(R.TR*R.nfft);
R.fit_range = [main.ple.fit_range(1) R.spectrum_max-2*delta_f];
R.fit_exclude_range = main.ple.fit_exclude_range;
R.low_label = main.ple.low_label;
R.low_range = main.ple.low_range;
R.high_range = [];
R.peak_frequency = .05;
R.peak_bounds = [];               % Same central bin +/- one bin as UESTC.
R.band_keys = {'low','peak'};
R.deviation_titles = {'Intrinsic 0.01-0.04 Hz','0.05 Hz'};
R.deviation_filenames = {'D1_deviation_0p01_0p04Hz','D2_deviation_peak'};
R.peak_title = 'ZJU: 0.05 Hz';
R.matched_names = {'First'};
R.n_perm = 10000;
R.seed = 1;
R.atlas = 'Brainnetome';
R.notes = ['Current ROI files contain 150/130 samples (Rest/Task); ', ...
    'do not discard another four volumes. The 29 available subjects are the final sample.'];
end
