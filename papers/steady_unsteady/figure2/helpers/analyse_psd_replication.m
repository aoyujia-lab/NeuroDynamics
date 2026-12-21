function R = analyse_psd_replication(config, session_only, matched_only)
% Full scans: whole-brain and ROI inference. Matched scans: whole-brain sensitivity.
if nargin<2, session_only=false; end
if nargin<3, matched_only=false; end
assert(~matched_only || session_only,'Matched-only analysis requires the run-wise analysis.');
R.config = config;
[psd_raw, R.freq, R.subjects, R.scan_lengths, matched_brain, R.matched_starts, run_brain, matched_run_brain] = ...
    calculate_replication_psd(config,matched_only);
if ~matched_only, R.brain_psd = squeeze(mean(psd_raw,2)); end
% Keep the displayed spectrum and the PLE analysis range separate.
analysis_idx = find(R.freq <= config.fit_range(2));
options = {'SessionNames', config.condition_names, 'NPerm', config.n_perm, ...
    'Seed', config.seed, 'FitRange', config.fit_range, 'LowRange', config.low_range, ...
    'HighRange', config.high_range, 'PeakFrequency', config.peak_frequency, ...
    'PeakBounds', config.peak_bounds, 'FitExcludeRange', config.fit_exclude_range, ...
    'LowLabel', config.low_label};
R.delta_f = (1/config.TR)/config.nfft;
R.matched_length = min(R.scan_lengths,[],2);
if matched_only
    R.matched_run_brain_psd = matched_run_brain;
else
    R.session_brain_psd = run_brain;
end
if ~session_only
    bins = mean_psd_by_range(psd_raw, num2cell(analysis_idx));
    f = num2cell(R.freq(analysis_idx));
    [bins.freq] = f{:};
    fprintf('%s: full-scan PSD/PLE resampling, n=%d, %d ROIs, common NFFT=%d\n', ...
        config.name, numel(R.subjects), config.nROI, config.nfft);
    R.stats = psd_ple_peak_stats(bins, options{:});
    clear psd_raw bins;

    R.matched = struct([]);
    for iw = 1:numel(config.matched_names)
        fprintf('%s: duration-matched %s segment, whole-brain inference\n', config.name, config.matched_names{iw});
        R.matched(iw).name = config.matched_names{iw};
        R.matched(iw).brain_psd = matched_brain(:,:,:,iw);
        R.matched(iw).stats = fit_brain(matched_brain(analysis_idx,:,:,iw),R.freq(analysis_idx),options);
    end

    R = joint_replication_brain_fdr(R);
end
R.session_stats = {};
if numel(config.sessions)>2
    R.session_eligible = hznu_run_eligibility(config,R.subjects,config.sessions(2:end));
    for run = 2:numel(config.sessions)
        fprintf('%s: %s vs %s, whole-brain analysis, NFFT=%d\n', ...
            config.name,config.sessions{run},config.sessions{1},config.nfft);
        pair = [1 run];
        use = R.session_eligible(:,run-1);
        if ~matched_only
            R.session_stats{run-1,1} = fit_brain(run_brain(analysis_idx,use,pair),R.freq(analysis_idx),options);
        end
        for w = 1:numel(config.matched_names)
            R.session_stats{run-1,w+1} = fit_brain(matched_run_brain(analysis_idx,use,pair,w),R.freq(analysis_idx),options);
        end
    end
end
end

function S = fit_brain(power,freq,options)
for k = 1:numel(freq)
    bins(k).freq = freq(k);
    bins(k).power_brain = squeeze(power(k,:,:));
    bins(k).power_roi = bins(k).power_brain;
end
S = psd_ple_peak_stats(bins,options{:});
end
