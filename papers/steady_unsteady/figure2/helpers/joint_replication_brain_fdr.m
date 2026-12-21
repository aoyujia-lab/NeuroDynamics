function R = joint_replication_brain_fdr(R)
% Full scans: one family per dataset. Sensitivity: also include segment choices.
for id = 1:numel(R)
    R(id).stats = joint_ple_brain_fdr(R(id).stats);
    if isempty(R(id).matched), continue; end
    nBand = numel(R(id).stats.brain.band);
    p = zeros(numel(R(id).matched),2+2*nBand);
    for iw = 1:numel(R(id).matched)
        S = joint_ple_brain_fdr(R(id).matched(iw).stats);
        R(id).matched(iw).stats = S;
        p(iw,1:2) = [S.brain.background_level.pair.p_perm S.brain.ple.pair.p_perm];
        for ib = 1:nBand
            p(iw,ib+2) = S.brain.band(ib).absolute.pair.p_perm;
            p(iw,ib+2+nBand) = S.brain.band(ib).deviation.pair.p_perm;
        end
    end
    joint_cols = [1 2 3+nBand:2+2*nBand];
    absolute_cols = 3:2+nBand;   % Absolute-power diagnostics remain a separate family.
    q = p;
    q(:,joint_cols) = spm_P_FDR(p(:,joint_cols));
    q(:,absolute_cols) = spm_P_FDR(p(:,absolute_cols));
    R(id).matched_q = q;
end
end
