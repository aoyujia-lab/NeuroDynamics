function write_figure2_roi_all_statistics(S,out)
% All ROI contrasts, including the main Steady-minus-Rest maps.
measures={S.roi.background_level,S.roi.ple}; labels={'background','exponent'};
for b=1:numel(S.roi.band)
    measures{end+1}=S.roi.band(b).absolute;
    labels{end+1}=['integrated_power_' S.roi.band(b).label];
    measures{end+1}=S.roi.band(b).deviation;
    labels{end+1}=['deviation_' S.roi.band(b).label];
end
rows={}; n=S.meta.nROI;
for m=1:numel(measures)
    A=measures{m};
    for p=1:size(S.meta.pairs,1)
        names=strsplit(S.meta.pair_names{p},'_minus_');
        direction=-1; contrast=[names{2} '_minus_' names{1}];
        if p==3, direction=1; contrast=S.meta.pair_names{p}; end
        ci=reshape(A.ci(:,p,:),n,2);
        if direction<0, ci=-fliplr(ci); end
        for roi=1:n
            shown=A.p_perm_fdr(roi,p)<.05;
            t=direction*A.t_lmm(roi,p);
            displayed=NaN; if shown, displayed=t; end
            rows(end+1,:)={labels{m},contrast,roi,direction*A.estimate(roi,p),t, ...
                A.p_perm(roi,p),A.p_perm_fdr(roi,p),shown,displayed,ci(roi,1),ci(roi,2),A.df(roi,p)};
        end
    end
end
T=cell2table(rows,'VariableNames',{'Metric','Contrast','ROI','Estimate','LMM_t', ...
    'p_permutation','q_permutation','Shown','Displayed_t','CI_low','CI_high','LMM_df'});
writetable(T,fullfile(out,'primary_ROI_statistics.tsv'),'FileType','text','Delimiter','\t');
end
