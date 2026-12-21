function R = figure4_uestc_residual(P, recalculate)
out = fullfile(P.results.revision,'figure3_psc_recorded_onsets');
if ~isfolder(out), mkdir(out); end
values_file = fullfile(out,'figure3_subject_values.mat');
result_file = fullfile(out,'figure3_condition_results.mat');
options.n_perm = 10000;
options.seed = 1;
C = params_main();
design = build_hrf_comparison_designs(P, C);
if ~recalculate && isfile(values_file)
    cached = load(values_file, 'R', 'options');
    recalculate = ~same_hrf_design(cached.R.design,design) || ~isfield(cached.R.meta,'power_scale');
end
%% Analysis: same HRF designs, with a separate matched Rest for each task
if recalculate || ~exist(values_file, 'file')
    subjects = dir(fullfile(P.data.roisignals, 'sub*'));
    subjects = subjects([subjects.isdir]);
    subjects=uestc_cohort(subjects,C);
    if ~isfile(fullfile(P.results.revision,'figure2_raw_and_ple','figure1_uestc_raw_and_ple_results.mat'))
        figure2_main(Plot=false);
    end
    A = load(fullfile(P.results.revision, 'figure2_raw_and_ple', ...
        'figure1_uestc_raw_and_ple_results.mat'), 'stats_ple', 'freq_out', 'C');
    check_spectral_settings(A.C,C,'Figure 2 UESTC input');
    R.config = C;
    R.subjects = {subjects.name};
    R.models = {'Canonical', 'Flexible'};
    R.source_data = P.data.roisignals;
    R.state_names = {'RestS', 'Steady', 'RestU', 'Unsteady'};
    R.state_labels = {'Rest(S)', 'Steady', 'Rest(U)', 'Unsteady'};
    % Each row defines a contrast as the second state minus the first.
    R.pairs = [1 2; 3 4; 4 2];
    R.contrast_labels = {'Steady - Rest(S)', 'Unsteady - Rest(U)', 'Steady - Unsteady'};
    R.freq = A.freq_out(:);
    df = C.data.FS/C.psd.nfft;
    keep = round(R.freq/df)+1;
    assert(all(diff(keep)==1) && all(abs((keep-1)*df-R.freq)<1e-12) ...
        && keep(1)>=2 && keep(end)<=C.psd.nfft/2, 'Invalid Figure 2 frequency grid');
    assert(numel(R.subjects)==47, 'Unexpected subject count');
    R.meta = A.stats_ple.meta;
    R.meta.power_scale = 'linear_psd';
    R.design = design;
    R.metric_names = {'raw_low', 'raw_0p083', 'raw_0p125', 'raw_broad', ...
        'background', 'exponent', 'deviation_low', 'deviation_0p083', ...
        'deviation_0p125', 'deviation_broad'};
    nSub = numel(R.subjects);
    nROI = C.data.nROI;
    nFreq = numel(R.freq);
    x = log(R.freq/R.meta.reference_frequency);
    fit_mask = R.meta.background_mask;

    for m = 1:2
        R.method(m).name = R.models{m};
        R.method(m).power = zeros(nFreq, nSub, 4);
        R.method(m).values = zeros(10, nSub, 4);
        R.method(m).roi_values = zeros(nROI, nSub, 4, 10);
        for k = 1:2
            inverse{k, m} = pinv(R.design(k).X{m});
        end
    end

    for isub = 1:nSub
        fprintf('HRF condition analysis: %d/%d\n',isub,nSub);
        for condition = 1:3
            data = load(fullfile(P.data.roisignals, subjects(isub).name, ...
                sprintf('ses-%d', condition), 'roisignals.mat'));
            if C.data.GSR, Y{condition} = double(data.roisignals_GSR');
            else, Y{condition} = double(data.roisignals_noGSR'); end
        end
        for m = 1:2
            for k = 1:2
                X = R.design(k).X{m};
                for condition = 1:2
                    session = 1;
                    if condition == 2, session = k+1; end
                    state = (k-1)*2+condition;
                    residual = Y{session}-X*(inverse{k, m}*Y{session});
                    density = periodogram(residual-mean(residual, 1), [], C.psd.nfft, C.data.FS);

                    density = density(keep, :);
                    brain = mean(density, 2);
                    R.method(m).power(:, isub, state) = brain;

                    [predicted,amplitude,exponent] = fit_linear_power_law([brain density],x,fit_mask);
                    R.method(m).roi_values(:, isub, state, 5) = amplitude(2:end)';
                    R.method(m).roi_values(:, isub, state, 6) = exponent(2:end)';
                    R.method(m).values(5:6, isub, state) = [amplitude(1);exponent(1)];
                    residual_psd = [brain density]-predicted;
                    for ib = 1:4
                        mask = R.meta.target(ib).mask;
                        R.method(m).roi_values(:, isub, state, ib) = (sum(density(mask,:),1)*df)';
                        R.method(m).roi_values(:, isub, state, ib+6) = (sum(residual_psd(mask,2:end),1)*df)';
                        R.method(m).values(ib, isub, state) = sum(brain(mask))*df;
                        R.method(m).values(ib+6, isub, state) = sum(residual_psd(mask,1))*df;
                    end
                end
            end
        end
    end
    save(values_file, 'R', 'options', '-v7.3');
else
    R = cached.R;
    options = cached.options;
    check_spectral_settings(R.config,C,values_file);
end

%% Statistics: only the three planned within-method condition contrasts
if recalculate || ~exist(result_file, 'file') || ~resampling_cache_current(result_file, design)
    nSub = numel(R.subjects);
    nROI = C.data.nROI;
    for m = 1:2
        fprintf('%s: whole-brain spectral metrics\n', R.models{m});
        S = hrf_spectral_tests(R.method(m).values, R.state_names, R.pairs, ...
            options.n_perm, options.seed);
        S = correct_fdr(S, {1:4, 5:10});       % BH-FDR families: 12 absolute PSD tests and 18 power-law tests.
        R.method(m).brain_stats = S;

        fprintf('%s: ROI sign-flip tests\n', R.models{m});
        values = reshape(permute(R.method(m).roi_values, [1 4 2 3]), nROI*10, nSub, 4);
        S = hrf_spectral_tests(values, R.state_names, R.pairs, ...
            options.n_perm, options.seed);
        S.q_perm = parcel_map_fdr(S.p_perm,nROI);
        R.method(m).roi_stats = S;

        nSub = numel(R.subjects);
        background = reshape(R.method(m).values(5, :, :), 1, nSub, 4);
        exponent = reshape(R.method(m).values(6, :, :), 1, nSub, 4);
        fitted = background.*exp(-log(R.freq/R.meta.reference_frequency).*exponent);
        ple_removed = R.method(m).power-fitted;
        R.method(m).fitted_ple = fitted;
        R.method(m).ple_removed = ple_removed;
    end
    R.meta.parcel_fdr='per_map';
    save(result_file, 'R', 'options', '-v7.3');
else
    load(result_file, 'R', 'options');
    check_spectral_settings(R.config,C,result_file);
    if ~isfield(R.meta,'parcel_fdr') || ~strcmp(R.meta.parcel_fdr,'per_map')
        for m=1:numel(R.method)
            R.method(m).roi_stats.q_perm = parcel_map_fdr(R.method(m).roi_stats.p_perm,C.data.nROI);
        end
        R.meta.parcel_fdr='per_map';
        save(result_file,'R','-append');
    end
end
write_figure4_condition_tables(R, options, out);


end

function S = correct_fdr(S, families)
S.q_perm = ones(size(S.p_perm));
for family = 1:numel(families)
    rows = families{family};
    p = S.p_perm(rows,:);
    S.q_perm(rows,:) = spm_P_FDR(p);
end
end

function current=resampling_cache_current(file, design)
cached=load(file,'R');
S=cached.R.method(1).brain_stats;
current=isfield(cached.R.method(1).roi_stats,'estimate_model') && same_hrf_design(cached.R.design,design) && isfield(cached.R.meta,'power_scale') && isfield(S,'inference_revision') ...
    && strcmp(S.inference_revision,'lmm_bootstrap_signflip_20261120');
end
