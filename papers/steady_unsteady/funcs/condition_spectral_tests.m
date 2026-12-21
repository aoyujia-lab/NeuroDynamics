function S = condition_spectral_tests(values,names,pairs,nPerm,seed,use_lmm)
% LMM condition contrasts with participant-bootstrap CIs and sign-flip p.
% For complete balanced pairs the bootstrap mean contrast is algebraically
% the same as the random-intercept LMM coefficient; no refit is needed for CI.
% ROI-only calls may retain their original paired-difference estimator.
% Rows are metrics/ROIs, columns participants, third dimension conditions.
if nargin<4, nPerm=10000; end
if nargin<5, seed=1; end
if nargin<6, use_lmm=true; end
S.pairs=pairs; S.session_names=names; S.nSub=size(values,2);
S.freq=(1:size(values,1))';
for ip=1:size(pairs,1)
    a=pairs(ip,1); b=pairs(ip,2);
    A=paired_resampling(values(:,:,b)-values(:,:,a),nPerm,seed);
    S.contrast_names{ip}=[names{b} '_minus_' names{a}];
    for field={'estimate','se','t','p_perm','dz'}
        name=field{1}; S.(name)(:,ip)=A.(name);
    end
    S.ci(:,ip,:)=reshape(A.ci,size(values,1),1,2);
    S.t_perm(:,ip)=A.t;
    if use_lmm
        L=lmm_condition_effects(values(:,:,[a b]),names([a b]));
        assert(max(abs(L.estimate-A.estimate))<1e-7,'Bootstrap and LMM estimands differ.');
        S.estimate(:,ip)=L.estimate; S.t(:,ip)=L.t; S.se(:,ip)=L.se; S.df(:,ip)=L.df;
    else
        S.df(:,ip)=S.nSub-1;
    end
end
S.n_bootstrap=10000; S.n_permutations=nPerm; S.seed=seed;
S.inference_revision='lmm_bootstrap_signflip_20261120';
end
