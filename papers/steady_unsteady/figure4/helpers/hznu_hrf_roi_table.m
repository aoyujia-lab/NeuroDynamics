function W = hznu_hrf_roi_table(R,H,keys,run,m)
% One complete run and HRF model, with separate FDR correction per map.
methods={'Canonical HRF','Flexible HRF'};
method=methods{m};
use=R(run).eligible;
nr=H.nROI;
n=nnz(use);
reported=[2 4 5 7];
U=hrf_spectral_tests(reshape(permute(R(run).roi_metrics(:,use,:,:,m),[1 4 2 3]), ...
    nr*numel(keys),n,2),R(run).states,[1 2],H.n_perm,1);
qroi=parcel_map_fdr(U.p_perm,nr);
W=table(repmat(run,numel(keys)*nr,1),repmat({method},numel(keys)*nr,1),repelem(keys',nr), ...
    repmat((1:nr)',numel(keys),1),repmat(n,numel(keys)*nr,1), ...
    U.estimate,U.ci(:,1,1),U.ci(:,1,2),U.dz,U.t,U.p_perm,qroi, ...
    'VariableNames',{'Run','HRF','Metric','ROI','N','Run_minus_Rest','CI95_low','CI95_high', ...
    'Cohen_dz','LMM_t','p_permutation','q_permutation'});
W.Displayed=ismember(W.Metric,keys(reported)); W.LMM_df=U.df;
end
