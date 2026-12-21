function F = figure2_hznu_joint_frequency(H,options,out)
% Average the six run-specific contrasts within each complete participant.
f = H.freq(:);
nRun = numel(H.config.sessions)-1;
eligible = all(H.scan_lengths(:,2:end)==mode(reshape(H.scan_lengths(:,2:end),[],1)),2);
eligible = eligible & all(H.session_eligible,2);
n = nnz(eligible);
assert(n>1,'HZNU needs at least two participants with all six full task runs.');
value = zeros(numel(f),n,nRun,2);
levels = zeros(numel(f),n,2,nRun,2);
for run = 1:nRun
    raw = H.session_brain_psd(:,eligible,[1 run+1]);
    fit = H.session_stats{run,1};
    use = eligible(H.session_eligible(:,run));
    background = reshape(fit.brain.subject.background_level(use,:),1,n,2);
    exponent = reshape(fit.brain.subject.ple(use,:),1,n,2);
    residual = raw-background.*exp(-exponent.*log(f/fit.meta.reference_frequency));
    levels(:,:,:,run,1) = raw;
    levels(:,:,:,run,2) = residual;
    value(:,:,run,1) = raw(:,:,2)-raw(:,:,1);
    value(:,:,run,2) = residual(:,:,2)-residual(:,:,1);
end
name = sprintf('Mean of %d runs − Rest (n = %d)',nRun,n);
fields = {'raw','ple_removed'};
values = cell(1,2);
for k = 1:2
    values{k} = cat(3,zeros(numel(f),n),mean(value(:,:,:,k),3));
    paired = mean(levels(:,:,:,:,k),4);
    S = hznu_frequency_lmm(paired,values{k},f,{'Rest','Mean of task runs'},options);
    S.contrast_names = {name};
    F.(fields{k}) = S;
end
F = frequency_ple_clusters(F,values,options);
F.name = H.config.name;
frequency = table();
clusters = table();
for k = 1:2
    S = F.(fields{k});
    frequency = [frequency;table(repmat(string(fields{k}),numel(f),1),repmat(n,numel(f),1),f, ...
        S.estimate,S.ci(:,1,1),S.ci(:,1,2),S.t_perm,S.p_perm,S.cluster_p,S.cluster_mask, ...
        S.se,S.t,S.df)]; %#ok<AGROW>
    rows = S.clusters{1};
    m = numel(rows);
    clusters = [clusters;table(repmat(string(fields{k}),m,1), ...
        reshape(string({rows.direction}),[],1),f([rows.start_idx]),f([rows.end_idx]), ...
        reshape([rows.mass],[],1),reshape([rows.p_cluster],[],1))]; %#ok<AGROW>
end
frequency.Properties.VariableNames = {'Spectrum','N','Frequency_Hz','Estimate','CI95_low','CI95_high', ...
    'Paired_t','Pointwise_p','Cluster_p_FWER','Significant_cluster','LMM_SE','LMM_t','LMM_df'};
clusters.Properties.VariableNames = {'Spectrum','Direction','FirstCenter_Hz','LastCenter_Hz','ClusterMass','Cluster_p_FWER'};
frequency.Paired_df = frequency.N-1;
writetable(frequency,fullfile(out,'HZNU_joint_frequency_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(clusters,fullfile(out,'HZNU_joint_frequency_clusters.tsv'),'FileType','text','Delimiter','\t');
end
