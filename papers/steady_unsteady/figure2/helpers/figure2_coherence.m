function figure2_coherence(P, C, panels, recalculate, do_plot)
if nargin < 5, do_plot = true; end
%% Analysis
out = fullfile(P.results.revision, 'coherence_raw_parcel_supplement');
if ~isfolder(out), mkdir(out); end
result_file = fullfile(out, 'coherence_raw_GSR_results.mat');

S = params_coherence(C);
f = S.freq;
pairs = nchoosek(1:3,2);

if recalculate || ~isfile(result_file)
    subjects = dir(fullfile(P.data.roisignals,'sub-*'));
    subjects=uestc_cohort(subjects,C);
    n = numel(subjects);
    roi = zeros(numel(f),C.data.nROI,n,3);
    for i = 1:n
        for c = 1:3
            scan = load(fullfile(P.data.roisignals,subjects(i).name,S.sessions{c}, ...
                'roisignals.mat'),S.signal_field);
            signal = scan.(S.signal_field)';
            if C.psd.linear_detrend, signal = detrend(signal,1); end
            roi(:,:,i,c) = coherence_welch_parcels(signal,S);
        end
    end

    brain = squeeze(mean(roi,2));
    band_roi = zeros(C.data.nROI,4,n,3);
    for b = 1:4
        band_roi(:,b,:,:) = permute(mean(roi(S.band_index{b},:,:,:),1),[2 1 3 4]);
    end
    band_brain = squeeze(mean(band_roi,1));
    save(result_file,'C','S','roi','brain','band_roi','band_brain','-v7.3');
else
    load(result_file,'S','brain','band_brain','band_roi');
    f = S.freq;
end

% Refresh inference without recalculating coherence.
B=coherence_band_tests(band_brain,S,pairs);
R=coherence_band_tests(reshape(band_roi,[],size(brain,2),3),S,pairs);
B.q=spm_P_FDR(B.p_perm);
R.q=parcel_map_fdr(R.p_perm,C.data.nROI);
F.raw=frequency_resampling_values(brain,f,S.conditions);
options=struct('seed',1,'n_perm',S.n_perm,'forming_alpha',.05,'cluster_alpha',.05);
F=frequency_ple_clusters(F,{brain},options);
save(result_file,'B','R','F','-append');

% All contrasts are exported. Brain panels follow Figure 2 and show Steady minus Rest.
[band,contrast] = ndgrid(string(S.band_names),string(B.contrast_names));
T = table(band(:),contrast(:),B.estimate(:),reshape(B.ci(:,:,1),[],1), ...
    reshape(B.ci(:,:,2),[],1),B.t(:),B.dz(:),B.p_perm(:),B.q(:), ...
    'VariableNames',{'Band','Contrast','DeltaMSC','CI95Low','CI95High','LMM_t','Cohen_dz','P_Permutation','Q_BH'});
T.LMM_df = B.df(:);
write_tsv(T,out,'whole_brain_band_statistics');
[parcel,band,contrast] = ndgrid(1:C.data.nROI,string(S.band_names),string(R.contrast_names));
T = table(parcel(:),band(:),contrast(:),R.estimate(:),R.t(:),R.t_perm(:),R.dz(:),R.p_perm(:),R.q(:), ...
    'VariableNames',{'Parcel','Band','Contrast','DeltaMSC','LMM_t','Paired_t','Cohen_dz','P_Permutation','Q_BH'});
T.LMM_df = R.df(:); T.Paired_df = repmat(size(brain,2)-1,height(T),1);
write_tsv(T,out,'parcel_band_statistics');

A = F.raw;
[frequency,contrast] = ndgrid(f,string(A.contrast_names));
T = table(frequency(:),contrast(:),A.estimate(:),reshape(A.ci(:,:,1),[],1), ...
    reshape(A.ci(:,:,2),[],1),A.t(:),A.p_perm(:),A.cluster_p(:),A.cluster_mask(:), ...
    'VariableNames',{'FrequencyHz','Contrast','DeltaMSC','CI95Low','CI95High','LMM_t','Pointwise_P_Permutation','P_ClusterFWER','SignificantCluster'});
T.LMM_df = A.df(:);
write_tsv(T,out,'frequency_statistics');
T = table('Size',[0 6], 'VariableTypes',{'string','string','double','double','double','double'}, ...
    'VariableNames',{'Contrast','Direction','StartHz','EndHz','ClusterMass','P_ClusterFWER'});
for c = 1:3
    for group = A.clusters{c}'
        T(end+1,:) = {string(A.contrast_names{c}),string(group.direction), ...
            f(group.start_idx),f(group.end_idx),group.mass,group.p_cluster};
    end
end
write_tsv(T,out,'frequency_clusters');

if do_plot
    draw_figure2_coherence(C,S,f,brain,band_brain,B,R,F,pairs,panels);
end
end

function T = coherence_band_tests(values,S,pairs)
% Match Figure 2: all three conditions share a participant random intercept.
% Paired sign flips use T.t_perm. Maps use the REML contrast statistic T.t.
T = condition_spectral_tests(values,S.conditions,pairs,S.n_perm,1,false);
L = balanced_lmm_contrasts(values,fliplr(pairs)); % second minus first
assert(max(abs(T.estimate-L.estimate),[],'all')<1e-10,'Coherence contrast mismatch.');
T.estimate = L.estimate;
T.se = L.se;
T.t = L.t;
T.df = L.df;
T.estimate_model = 'Coherence ~ Condition + (1|Subject), REML';
end

function write_tsv(T,out,name)
writetable(T,fullfile(out,[name '.tsv']),'FileType','text','Delimiter','\t');
end
