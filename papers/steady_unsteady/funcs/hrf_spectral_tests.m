function S = hrf_spectral_tests(values,names,pairs,nPerm,seed)
% Fit each matched contrast separately, as in the whole-brain HRF models.
% Retain paired sign flips, bootstrap intervals and dz for inference.
S = condition_spectral_tests(values,names,pairs,nPerm,seed,false);
S.df = zeros(size(S.estimate));
for ip = 1:size(pairs,1)
    % The balanced REML solver subtracts the second condition from the first.
    L = balanced_lmm_contrasts(values(:,:,pairs(ip,:)),[2 1]);
    assert(all(abs(L.estimate-S.estimate(:,ip))<1e-7),'HRF contrast mismatch.');
    S.estimate(:,ip) = L.estimate;
    S.t(:,ip) = L.t;
    S.se(:,ip) = L.se;
    S.df(:,ip) = L.df;
end
S.estimate_model = 'Value ~ Condition + (1|Subject), REML';
end
