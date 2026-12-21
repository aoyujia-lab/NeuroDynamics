function [R,H] = resample_hznu_hrf(R,H,subjects,keys,out)
% Refresh inference from saved HRF coefficients/spectra. Activation stays t.
nr=H.nROI;
eligible=hznu_run_eligibility(H,subjects,H.sessions);
keys=strrep(keys,'0p018','0p0172');
methods={'Canonical HRF','Flexible HRF'};
families={1:3,4:8}; reported=[2 4 5 7];
act_table=table(); corr_table=table(); map_summary=table();
brain_table=table(); roi_table=table(); subject_table=table();
for run=1:numel(R)
    use=eligible(:,run);
    R(run).eligible=use;
    n=nnz(use);
    included=subjects(use);
    for m=1:2
        method=methods(m); beta=R(run).beta(:,use,m);
        [~,p,ci,T]=ttest(beta,0,'Dim',2);
        q = spm_P_FDR(p);
        R(run).act_map(:,m)=T.tstat;
        R(run).act_map(q>=.05,m)=NaN;
        A=table(repmat(run,nr,1),repmat({method},nr,1),(1:nr)',repmat(n,nr,1), ...
            mean(beta,2),ci(:,1),ci(:,2),T.tstat/sqrt(n),T.tstat,p,q,sum(~isnan(beta),2)-1, ...
            'VariableNames',{'Run','HRF','ROI','N','MeanBeta','CI95_low','CI95_high', ...
            'Cohen_d','t','p','q_per_map','df'});
        act_table=[act_table;A];
        corr=correlation_resampling(beta,R(run).before(:,use,2),10000,1);
        C=[corr.r corr.ci corr.p_perm];
        q=parcel_map_fdr(C(:,4),nr);
        R(run).corr_map(:,m)=C(:,1); R(run).corr_map(q>=.05,m)=NaN;
        B=table(repmat(run,nr,1),repmat({method},nr,1),repmat({'~0.0172 Hz (task)'},nr,1), ...
            (1:nr)',repmat(n,nr,1),C(:,1),C(:,2),C(:,3),C(:,4),q, ...
            'VariableNames',{'Run','HRF','PSDBand','ROI','N','Pearson_r','CI95_low','CI95_high', ...
            'p','q_per_map'});
        corr_table=[corr_table;B];
        [~,peak]=max(abs(C(:,1)));
        M=table(run,{method},n,nnz(isfinite(R(run).act_map(:,m))),nnz(q<.05),peak, ...
            C(peak,1),C(peak,2),C(peak,3),C(peak,4),q(peak), ...
            'VariableNames',{'Run','HRF','N','Activation_ROIs_q_lt_0p05', ...
            'Correlation_ROIs_q_lt_0p05','PeakCorrelation_ROI','Peak_signed_r', ...
            'CI95_low','CI95_high','p','q_per_map'});
        map_summary=[map_summary;M];
        Y=R(run).brain_metrics(:,use,:,m);
        S=condition_spectral_tests(Y,R(run).states,[1 2],H.n_perm,1);
        q=family_q(S.p_perm,families);
        R(run).plot_q(:,m)=q;

        W=table(repmat(run,numel(keys),1),repmat({method},numel(keys),1),keys',repmat(n,numel(keys),1), ...
            S.estimate,S.ci(:,1,1),S.ci(:,1,2),S.dz,S.t,S.p_perm,q, ...
            'VariableNames',{'Run','HRF','Metric','N','Run_minus_Rest','CI95_low','CI95_high', ...
            'Cohen_dz','LMM_t','p_permutation','q_permutation'});
        W.Displayed=ismember(W.Metric,keys(reported)); W.LMM_df=S.df;
        brain_table=[brain_table;W];
        W=hznu_hrf_roi_table(R,H,keys,run,m);
        roi_table=[roi_table;W];
        [metric,subject,state]=ndgrid(1:numel(keys),1:n,1:2);
        W=table(repmat(run,numel(Y),1),repmat({method},numel(Y),1),reshape(included(subject),[],1), ...
            reshape(R(run).states(state),[],1),reshape(keys(metric),[],1),Y(:), ...
            'VariableNames',{'Run','HRF','Subject','State','Metric','Value'});
        subject_table=[subject_table;W(ismember(W.Metric,keys(reported)),:)];
    end
    fprintf('HZNU inference: Run %d/%d complete\n',run,numel(R));
end
tables={act_table,corr_table,map_summary,brain_table,roi_table,subject_table, ...
    brain_table(brain_table.Run>=2,:),map_summary(map_summary.Run>=2,:)};
names={'activation_ROI_statistics','before_HRF_PSD_correlation_ROI_statistics', ...
    'before_HRF_PSD_correlation_map_summary','residual_PSD_wholebrain_statistics', ...
    'residual_PSD_ROI_statistics','residual_PSD_subject_values', ...
    'Run2_to_Run6_residual_PSD_statistics','Run2_to_Run6_activation_correlation_summary'};
for k=1:numel(tables)
    writetable(tables{k},fullfile(out,[names{k} '.tsv']),'FileType','text','Delimiter','\t');
end
H.inference_revision='per_map_roi_reml_v4';
writelines(["Activation: canonical-basis beta against zero, one-sample parametric t, BH-FDR per map."; ...
    "Correlations: across participants, task beta versus absolute pre-HRF PSD; paired bootstrap percentile 95% CI and two-sided participant correspondence permutation."; ...
    "Whole-brain and ROI condition comparisons: REML random-intercept LMM estimates/t, participant-bootstrap percentile 95% CI and paired-t sign-flip p."; ...
    "10,000 draws per test. Bootstrap seed 1, sign-flip seed 2, correlation permutation seed 3."; ...
    "Whole-brain PSD and PLE families are separate within each run and HRF model. Each regional map uses BH-FDR across its parcels."; ...
    "Run-specific acquisition QC excludes the affected task scan and its paired Rest data from that run's comparison."], ...
    fullfile(out,'methods.txt'));
end

function q=family_q(p,families)
q=nan(size(p));
for k = 1:numel(families)
    ids = families{k};
    q(ids) = spm_P_FDR(p(ids));
end
end
