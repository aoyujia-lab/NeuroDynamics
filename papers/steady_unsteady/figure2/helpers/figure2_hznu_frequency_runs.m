function figure2_hznu_frequency_runs(H, reference, options, folder)
% Apply the original frequency-resolved analysis to each full HZNU run.
nRun = numel(H.config.sessions)-1;
f = H.freq(:);
fields = {'raw', 'ple_removed'};
frequency_tables = cell(nRun, 2);
cluster_tables = cell(nRun, 2);
task_lengths = H.scan_lengths(:, 2:end);
task_length = mode(task_lengths(:));

for run = 1:nRun
    pair = [1 run+1];
    % Pair each task scan with the same participant's Rest. Omit truncated tasks.
    eligible = H.scan_lengths(:, pair(2)) == task_length & H.session_eligible(:,run);
    n = nnz(eligible);
    fit = H.session_stats{run, 1};
    raw = H.session_brain_psd(:, eligible, pair);
    use = eligible(H.session_eligible(:,run));
    background = reshape(fit.brain.subject.background_level(use, :), 1, n, 2);
    exponent = reshape(fit.brain.subject.ple(use, :), 1, n, 2);
    residual = raw-background.*exp(-exponent.*log(f/fit.meta.reference_frequency));
    values = {raw, residual};
    names = {'Rest', sprintf('Run %d', run)};
    F = struct();
    for scale = 1:2
        S = hznu_frequency_lmm(values{scale},values{scale},f,names,options);
        F.(fields{scale}) = S;
    end
    F = frequency_ple_clusters(F, values, options);
    for scale = 1:2
        name = fields{scale};
        S = F.(name);
        if run == 1 && ~isempty(reference)
            check_reference(S, reference.(name));
        end
        frequency_tables{run, scale} = table(repmat(run, numel(f),1), ...
            repmat(n, numel(f),1), repmat(string(name), numel(f),1), ...
            f, S.estimate, S.ci(:,1,1), S.ci(:,1,2), S.t_perm, S.p_perm, ...
            S.cluster_t, S.cluster_p, S.cluster_mask, S.se, S.t, S.df, repmat(n-1,numel(f),1), 'VariableNames', ...
            {'Run','N','Spectrum','Frequency_Hz','Estimate','CI_low','CI_high', ...
            'Paired_t','Pointwise_p_signflip','Cluster_t','Cluster_p_FWER','Significant_cluster', ...
            'LMM_SE','LMM_t','LMM_df','Paired_df'});
        groups = S.clusters{1};
        m = numel(groups);
        p = reshape([groups.p_cluster], [], 1);
        cluster_tables{run, scale} = table(repmat(run, m,1), repmat(n, m,1), ...
            repmat(string(name), m,1), reshape(string({groups.direction}), [], 1), ...
            f([groups.start_idx]), f([groups.end_idx]), reshape([groups.mass], [], 1), ...
            p, p < options.cluster_alpha, 'VariableNames', ...
            {'Run','N','Spectrum','Direction','FirstCenter_Hz','LastCenter_Hz', ...
            'ClusterMass','Cluster_p_FWER','Significant'});
    end
    fprintf('HZNU frequency analysis: Run %d vs Rest, %d complete pairs\n', run, n);
end

if ~isfolder(folder), mkdir(folder); end
writetable(vertcat(frequency_tables{:}),fullfile(folder,'HZNU_run_frequency_statistics.tsv'), ...
    'FileType','text','Delimiter','\t');
writetable(vertcat(cluster_tables{:}),fullfile(folder,'HZNU_run_frequency_clusters.tsv'), ...
    'FileType','text','Delimiter','\t');
end

function check_reference(S, original)
assert(isequal(S.freq, original.freq) && ...
    max(abs(S.estimate-original.estimate), [], 'all') < 1e-7 && ...
    max(abs(S.ci-original.ci), [], 'all') < 1e-9 && ...
    isequal(S.p_perm, original.p_perm) && ...
    isequal(S.cluster_mask, original.cluster_mask) && ...
    isequal(S.cluster_p, original.cluster_p), ...
    'HZNU Run 1 did not reproduce the original frequency-resolved result.');
end
