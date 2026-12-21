function write_figure2_roi_contrasts(S, out)
% Match the contrast directions used by the supplementary brain maps.
contrasts = ["Steady minus Unsteady", "Unsteady minus Rest"];
pair_ids = [3 2];
directions = [1 -1];
bands = ["0.01–0.04 Hz", "0.083 Hz", "0.125 Hz", "0.0625–0.25 Hz"];
measures = [{S.roi.band.absolute}, {S.roi.background_level,S.roi.ple}, {S.roi.band.deviation}];
metric_names = [repmat("Integrated band power",1,4), "PLE background", "PLE exponent", ...
    repmat("Frequency-specific deviation",1,4)];
band_names = [bands, "", "", bands];
roi = (1:size(measures{1}.estimate,1))';
nROI = numel(roi);
rows = cell(numel(measures),numel(contrasts));
for m = 1:numel(measures)
    s = measures{m};
    for c = 1:numel(contrasts)
        p = pair_ids(c);
        estimate = directions(c)*s.estimate(:,p);
        ci=reshape(s.ci(:,p,:),nROI,2);
        if directions(c)<0, ci=-fliplr(ci); end
        rows{m,c} = table(repmat(contrasts(c),nROI,1),repmat(metric_names(m),nROI,1), ...
            repmat(band_names(m),nROI,1),roi,repmat(S.meta.nSubj,nROI,1), ...
            estimate,ci(:,1),ci(:,2),directions(c)*s.t_lmm(:,p), ...
            directions(c)*s.dz(:,p),s.p_perm(:,p),s.p_perm_fdr(:,p),s.df(:,p), ...
            'VariableNames',{'Contrast','Metric','Band','ROI','N','Estimate','CI95_low','CI95_high', ...
            'LMM_t','Cohen_dz','p_permutation','q_permutation','LMM_df'});
    end
end
rows = rows';
writetable(vertcat(rows{:}),fullfile(out,'UESTC_ROI_contrast_statistics.tsv'), ...
    'FileType','text','Delimiter','\t');
end
