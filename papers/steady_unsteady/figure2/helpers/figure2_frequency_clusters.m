function figure2_frequency_clusters(P, C, panels, recalculate, do_plot)
if nargin < 5, do_plot = true; end
%% Setup
parent = fullfile(P.results.revision, 'figure2_raw_and_ple');
out = fullfile(parent, 'frequency_supplement');
if ~exist(out, 'dir'), mkdir(out); end
result_file = fullfile(out, 'raw_and_ple_frequency_adjusted_24_20.mat');
options.n_perm = C.stats.n_perm;
options.seed = 1;
options.forming_alpha = .05;
options.cluster_alpha = .05;

%% Analysis: observed PSD and signed PSD residuals.
if isfile(result_file) && ~recalculate
    cached=load(result_file,'frequency_results','options');
    recalculate=~isfield(cached.options,'power_scale');
    scans=load(fullfile(out,'replication_adjusted_24_20.mat'),'replication');
    for id=1:2
        recalculate=recalculate || ~isequaln(scans.replication(id).brain_psd,cached.frequency_results(id+1).raw_values);
    end
end
options.power_scale='linear_psd';
if recalculate || ~exist(result_file, 'file')
    A = load(fullfile(parent, 'figure1_uestc_raw_and_ple_results.mat'), ...
        'brain_psd', 'freq_out', 'stats_ple');
    B = load(fullfile(out, 'replication_adjusted_24_20.mat'), 'replication');
    data(1).name = 'UESTC';
    data(1).power = A.brain_psd;
    data(1).freq = A.freq_out(:);
    data(1).fit = A.stats_ple;
    data(1).names = {'Rest', 'Steady', 'Unsteady'};
    for id = 1:2
        data(id+1).name = B.replication(id).config.name;
        data(id+1).power = B.replication(id).brain_psd;
        data(id+1).freq = B.replication(id).freq(:);
        data(id+1).fit = B.replication(id).stats;
        data(id+1).names = B.replication(id).config.condition_names;
    end

    for id = 1:3
        f = data(id).freq;
        raw = data(id).power;
        [nFreq, nSub, nSes] = size(raw);
        fit = data(id).fit;
        background = reshape(fit.brain.subject.background_level, 1, nSub, nSes);
        exponent = reshape(fit.brain.subject.ple, 1, nSub, nSes);
        x = reshape(log(f/fit.meta.reference_frequency), nFreq, 1, 1);
        fitted_ple = background.*exp(-exponent.*x);
        residual = raw-fitted_ple;

        F = struct();
        F.raw = frequency_resampling_values(raw, f, data(id).names);
        F.ple_removed = frequency_resampling_values(residual, f, data(id).names);
        F = frequency_ple_clusters(F, {raw, residual}, options);
        F.name = data(id).name;
        F.raw_values = raw;
        F.ple_removed_values = residual;
        F.fitted_ple = fitted_ple;
        F.reference_frequency = fit.meta.reference_frequency;
        F.fit_range = fit.meta.fit_range;
        frequency_results(id) = F;
    end
    save(result_file, 'frequency_results', 'options', 'C', '-v7.3');
else
    load(result_file, 'frequency_results', 'options', 'C');
end

fields = {'raw', 'ple_removed'};
% Cache validation is specific to the inferential method.
for id=1:numel(frequency_results)
    F=frequency_results(id);
    if ~isfield(F.raw,'inference_revision') || ~strcmp(F.raw.inference_revision,'lmm_bootstrap_signflip_20261120')
        F.raw=frequency_resampling_values(F.raw_values,F.raw.freq,F.raw.session_names,F.raw);
        F.ple_removed=frequency_resampling_values(F.ple_removed_values,F.ple_removed.freq,F.ple_removed.session_names,F.ple_removed);
        F=frequency_ple_clusters(F,{F.raw_values,F.ple_removed_values},options);
        frequency_results(id)=F;
    end
end
save(result_file,'frequency_results','options','C','-v7.3');

%% Tables: every frequency and every observed cluster
rows = {};
cluster_rows = {};
for id = 1:3
    for scale = 1:2
        S = frequency_results(id).(fields{scale});
        delta_f = mean(diff(S.freq));
        for ip = 1:size(S.pairs, 1)
            for i = 1:numel(S.freq)
                rows(end+1, :) = {frequency_results(id).name, fields{scale}, ...
                    S.contrast_names{ip}, S.freq(i), S.estimate(i, ip), ...
                    S.ci(i, ip, 1), S.ci(i, ip, 2), S.t(i, ip), S.df(i, ip), ...
                    S.p_perm(i, ip), S.cluster_t(i, ip), S.cluster_p(i, ip), S.cluster_mask(i, ip), size(frequency_results(id).raw_values,2)-1};
            end
            groups = S.clusters{ip};
            for k = 1:numel(groups)
                c = groups(k);
                cluster_rows(end+1, :) = {frequency_results(id).name, fields{scale}, ...
                    S.contrast_names{ip}, c.direction, S.freq(c.start_idx), S.freq(c.end_idx), ...
                    S.freq(c.start_idx)-delta_f/2, S.freq(c.end_idx)+delta_f/2, ...
                    numel(c.idx), c.mass, c.p_cluster, c.p_cluster < options.cluster_alpha};
            end
        end
    end
end
frequency_table = cell2table(rows, 'VariableNames', {'Dataset', 'Spectrum', 'Contrast', ...
    'Frequency_Hz', 'LMM_estimate', 'CI_low', 'CI_high', 'LMM_t', 'LMM_df', 'Pointwise_p_signflip', ...
    'Cluster_t', 'Cluster_p_FWER', 'Significant_cluster', 'Cluster_df'});
cluster_table = cell2table(cluster_rows, 'VariableNames', {'Dataset', 'Spectrum', 'Contrast', ...
    'Direction', 'FirstCenter_Hz', 'LastCenter_Hz', 'LowerBinEdge_Hz', 'UpperBinEdge_Hz', ...
    'nBins', 'ClusterMass', 'Cluster_p_FWER', 'Significant'});
writetable(frequency_table, fullfile(out, 'all_frequency_statistics.tsv'), 'FileType', 'text', 'Delimiter', '\t');
writetable(cluster_table, fullfile(out, 'all_frequency_clusters.tsv'), 'FileType', 'text', 'Delimiter', '\t');
writetable(cluster_table(cluster_table.Significant, :), fullfile(out, 'significant_frequency_clusters.tsv'), ...
    'FileType', 'text', 'Delimiter', '\t');


% Keep the individual-run tables and use the complete six-run mean in the panels.
H = load(fullfile(out,'replication_adjusted_24_20.mat'),'hznu_sessions');
% Run 1 here uses the 20 complete participants, unlike the 24 paired scans.
figure2_hznu_frequency_runs(H.hznu_sessions,[],options,fullfile(out,'HZNU','Runs'));
joint = figure2_hznu_joint_frequency(H.hznu_sessions,options,out);
frequency_results(2).raw = joint.raw;
frequency_results(2).ple_removed = joint.ple_removed;
if do_plot
    draw_figure2_frequency_clusters(frequency_results,C,panels,options.cluster_alpha);
end
end
