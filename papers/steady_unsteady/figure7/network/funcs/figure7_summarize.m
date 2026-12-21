function R = figure7_summarize(out)
% Read the seed files and summarize network power and coherence across seeds.

%% Settings and result arrays
load(fullfile(out, 'analysis_definition.mat'), 'C', 'F', 'SC', 'D', 'J', 'plan');
for input = 1:numel(SC.input_ids)
    SC.atlas.(['Input_' SC.input_names{input}]) = ismember((1:360)', SC.input_ids{input});
end
nJob = height(J);
nSeed = numel(F.seeds);
nNet = numel(F.networks);
f = (0:F.nfft/2)'*C.data.FS/F.nfft;
keep = find(f >= F.frequency_limits(1) & f <= F.frequency_limits(2));
keep(end) = [];
R.freq = f(keep);
R.df = C.data.FS/F.nfft;
for band = 1:2
    [~, center] = min(abs(R.freq-F.target_frequencies(band)));
    R.bands{band} = center-1:center+1;
end
R.power = nan(nJob, nSeed, 2, nNet);
R.coherence = R.power;
R.stimulus_coherence = R.power;
R.variance = nan(nJob, nSeed, nNet);
R.mean_bold = R.variance;
R.class_power = nan(nJob, nSeed, 2, 2);
R.class_coherence = R.class_power;
R.status = zeros(nJob, nSeed);
R.seconds = nan(nJob, nSeed);
R.reference_psd = nan(numel(keep), nNet, 4, nSeed);
R.reference_coherence = R.reference_psd;
null_audit = {};
%% Read each seed
for iseed = 1:nSeed
    file = fullfile(out, sprintf('seed_%03d.mat', F.seeds(iseed)));
    if ~exist(file, 'file')
        continue;
    end
    m = matfile(file);
    done = m.done;
    R.status(:, iseed) = double(done);
    R.seconds(:, iseed) = m.wall_seconds;
    R.seconds(done == 0, iseed) = NaN;
    A = load(file, 'audit');
    null_audit(end+1, :) = {F.seeds(iseed), A.audit.seed, A.audit.degree_error, A.audit.relative_strength_error, A.audit.iterations};
    power = m.power_roi;
    coh = m.network_coherence;
    class_coh = m.class_coherence;
    variance = m.time_variance;
    mean_bold = m.mean_bold;
    stimulus = m.stimulus_coherence;
    power(:, :, done ~= 1) = NaN;
    coh(:, :, done ~= 1) = NaN;
    class_coh(:, :, done ~= 1) = NaN;
    variance(:, done ~= 1) = NaN;
    mean_bold(:, done ~= 1) = NaN;
    stimulus(:, :, done ~= 1) = NaN;
    for band = 1:2
        for network = 1:nNet
            R.power(:, iseed, band, network) = reshape(mean(power(band, SC.group == network, :), 2), [], 1);
            R.coherence(:, iseed, band, network) = reshape(mean(coh(R.bands{band}, network, :), 1), [], 1);
            R.stimulus_coherence(:, iseed, band, network) = reshape(stimulus(band, network, :), [], 1);
        end
    end
    for network = 1:nNet
        R.variance(:, iseed, network) = mean(variance(SC.group == network, :), 1)';
        R.mean_bold(:, iseed, network) = mean(mean_bold(SC.group == network, :), 1)';
    end
    for input_set = 1:numel(SC.input_ids)
        jobs = find(J.InputSet == input_set);
        input = SC.input_ids{input_set};
        groups = {input, setdiff(1:360, input)};
        for class = 1:2
            for band = 1:2
                R.class_power(jobs, iseed, band, class) = reshape(mean(power(band, groups{class}, jobs), 2), [], 1);
                R.class_coherence(jobs, iseed, band, class) = reshape(mean(class_coh(R.bands{band}, class, jobs), 1), [], 1);
            end
        end
    end
    for ref = 1:4
        job = plan.smoke_order(ref);
        if done(job) == 1
            R.reference_psd(:, :, ref, iseed) = m.network_psd(:, :, job);
            R.reference_coherence(:, :, ref, iseed) = m.network_coherence(:, :, job);
        end
    end
end
if strcmp(F.run_mode, 'smoke')
    selected = plan.smoke_order(1:F.smoke_jobs);
else
    selected = 1:nJob;
end
R.n_expected = numel(selected)*nSeed;
R.n_finished = nnz(R.status(selected, :)>0);
R.n_invalid = nnz(R.status(selected, :) == 2);
R.all_complete = R.n_finished == R.n_expected;
R.C = C;
R.F = F;
R.SC = SC;
R.D = D;
R.J = J;
R.plan = plan;
R.selected = selected;
R.complete_seeds = sum(R.status>0, 2);
R.invalid_seeds = sum(R.status == 2, 2);
%% Save summary and tables
save(fullfile(out, 'figure6_summary.mat'), 'R', '-v7.3');
writetable(SC.atlas, fullfile(out, 'atlas_and_networks.tsv'), 'FileType', 'text', 'Delimiter', '\t');
if ~isempty(null_audit)
    writetable(cell2table(null_audit, 'VariableNames', {'NoiseSeed', 'SCNullSeed', 'DegreeError', 'RelativeStrengthError', 'BalancingIterations'}), ...
        fullfile(out, 'shuffled_SC_audit.tsv'), 'FileType', 'text', 'Delimiter', '\t');
end
sc_audit = table(360, nnz(SC.raw)/(360*359), SC.minimum_weight, SC.maximum_weight, ...
    SC.maximum_asymmetry, max(abs(sum(SC.weights, 2)-1)), ...
    'VariableNames', {'Parcels', 'OffDiagonalDensity', 'MinimumPositiveWeight', 'MaximumWeight', ...
    'MaximumRawAsymmetry', 'MaximumNormalizedRowSumError'});
writetable(sc_audit, fullfile(out, 'connectome_audit.tsv'), 'FileType', 'text', 'Delimiter', '\t');
status = [J table(R.complete_seeds, sum(R.status == 1, 2), R.invalid_seeds, mean(R.seconds, 2, 'omitnan'), ...
    'VariableNames', {'FinishedSeeds', 'ValidSeeds', 'InvalidSeeds', 'MeanSeconds'})];
writetable(status, fullfile(out, 'simulation_status.tsv'), 'FileType', 'text', 'Delimiter', '\t');
rows = {};
completed = find(R.complete_seeds>0);
for job = completed'
    for band = 1:2
        for network = 1:nNet
            power = reshape(R.power(job, :, band, network), 1, []);
            coh = reshape(R.coherence(job, :, band, network), 1, []);
            baseline = plan.baseline(job);
            change = power-reshape(R.power(baseline, :, band, network), 1, []);
            [mu, lo, hi, n] = interval(power);
            [delta, dl, dh, ~] = interval(change);
            [c, cl, ch, nc] = interval(coh);
            [v, vl, vh, ~] = interval(reshape(R.variance(job, :, network), 1, []));
            [s, sl, sh, ns] = interval(reshape(R.stimulus_coherence(job, :, band, network), 1, []));
            rows(end+1, :) = {job, F.target_frequencies(band), F.networks{network}, ...
                mu, lo, hi, delta, dl, dh, n, c, cl, ch, nc, v, vl, vh, s, sl, sh, ns};
        end
    end
end
names = {'Job', 'Frequency_Hz', 'Network', 'MeanAbsolutePower', 'CI_low', 'CI_high', ...
    'MeanTaskMinusRest', 'DifferenceCI_low', 'DifferenceCI_high', 'ValidSeeds', ...
    'MeanMSC', 'MSC_CI_low', 'MSC_CI_high', 'MSCValidSeeds', ...
    'MeanROITimeVariance', 'VarianceCI_low', 'VarianceCI_high', ...
    'MeanStimulusMSC', 'StimulusMSC_CI_low', 'StimulusMSC_CI_high', 'StimulusMSCValidSeeds'};
if ~isempty(rows)
    writetable(cell2table(rows, 'VariableNames', names), fullfile(out, 'network_summary.tsv'), ...
        'FileType', 'text', 'Delimiter', '\t');
end
write_methods(out, R);
end

function [mu, lo, hi, n] = interval(x)
x = x(isfinite(x));
n = numel(x);
mu = mean(x);
half = NaN;
if n >= 2
    df = n-1;
    critical = sqrt(df*(1/betaincinv(.05, df/2, .5)-1));
    half = critical*std(x)/sqrt(n);
end
lo = mu-half;
hi = mu+half;
end

function write_methods(out, R)
F = R.F;
C = R.C;
SC = R.SC;
if isfield(R.plan, 'default_controls')
    input_design = sprintf(['VIS/SMN receives task input at amplitude %.3g. ', ...
        'Gains are fixed at alpha=%.3g, beta=%.3g and r0=%.3g. Each SC uses its own zero-input Rest.'], ...
        C.jr.stim, C.jr.alpha, C.jr.beta, C.jr.r0);
else
    input_design = 'Alternative input controls use equal-size bilateral subsets selected before simulation.';
end
file = fopen(fullfile(out, 'Figure7_methods.txt'), 'w');
fprintf(file, ['Figure 7: model-dependent network responses, not identified neurotransmitter mechanisms.\n', ...
    'Mode=%s; %d/%d seed-jobs finished; invalid=%d. Smoke output is a pipeline test, not scientific evidence.\n', ...
    'SC file: %s. %s. Raw linear weights are symmetric; model W(i,j) weights source j -> target i. ', ...
    'Row normalization creates effective input weights, not anatomical directionality. No AAL90 matrix is loaded.\n', ...
    'Source documentation: https://pmc.ncbi.nlm.nih.gov/articles/PMC7920542/\n', ...
    'Parcel labels are aligned to the independent Glasser/CAB-NP atlas. Input counts: %s. %s\n', ...
    'Shuffled SC: dense graph degree is preserved exactly; symmetric strength balancing to tolerance %.3g; ', ...
    'weight histograms are not fixed. One seeded null matrix per noise seed, reused across gain/condition comparisons.\n', ...
    'Stimulus onsets: %s. Steady periods=12/8 s, right offset=2 s; pulse width=%.3g s. ', ...
    'Unsteady uses actual recorded onsets with right shift %.3g s, pulse width %.3g s. ', ...
    'Two streams are summed into every chosen input parcel; this is a simplified spatial projection.\n', ...
    'Stimuli begin AFTER the %.3g-s Balloon settling stage; the first %d BOLD TRs are then removed. ', ...
    'This aligns retained timing to the empirical primary analysis, rather than shifting 8-s phase by a 60-s task trim.\n', ...
    'Original neural Euler equations, initial states, dt=%.4g s and sigma*randn noise convention are retained. ', ...
    'p_eff=p+sigma*noise+u(t). alpha scales long-range input, beta inhibitory feedback, r0 the pyramidal sigmoid slope.\n', ...
    'PSD: subtract temporal mean, rectangular periodogram, FS=%.4g Hz, NFFT=%d; retain %.10g <= f < %.10g Hz. ', ...
    'No zscore or fractional normalization. Absolute band power is sum(PSD)*delta-f, nearest target bin +/-1. ', ...
    'Density units: model BOLD^2/Hz; integrated power: model BOLD^2. Mean BOLD and population variance are saved per parcel.\n', ...
    'MSC: MATLAB mscohere, Hamming window=%d TRs, overlap=%d TRs. ', ...
    'Source is the mean input-parcel BOLD; a target in the input set is removed from its own source mean. ', ...
    'Network curves average parcel-level MSC, not a single Fourier coefficient or all pairwise edges. ', ...
    'Zero padding does not create extra independent windows. No BOLD phase lag is interpreted as directionality.\n', ...
    'Means and pointwise t-based 95%% CIs describe independent simulation seeds, not human-subject inference. ', ...
    'Invalid cases remain explicitly flagged; undefined coherence remains NaN. Parameter-grid points are not treated as independent subjects.\n', ...
    'Spatial agreement uses fixed default gains and all 47 participants in figure7_spatial_agreement. ', ...
    'It compares log power changes across 261 non-input parcels with 10000 participant and seed bootstrap draws. ', ...
    'This does not establish cholinergic/noradrenergic causality, ', ...
    'conserved power transfer, or superiority to every additive model.\n'], ...
    F.run_mode, R.n_finished, R.n_expected, R.n_invalid, SC.source_file, SC.method, ...
    mat2str(cellfun(@numel, SC.input_ids)), input_design, F.strength_tolerance, F.event_file, ...
    F.steady_pulse_width, F.right_unsteady_shift, F.unsteady_pulse_width, ...
    F.balloon_trim_sec, F.drop_TR, C.jr.dt, C.data.FS, F.nfft, F.frequency_limits, F.welch_window, F.welch_overlap);
fclose(file);
end
