function write_figure2_wholebrain_statistics(S,out)
% Export whole-brain condition differences and adjusted tests.
rows={};
measures={S.brain.background_level,S.brain.ple}; labels={'background','exponent'};
family={'Joint primary components','Joint primary components'};
for ib=1:numel(S.brain.band)
    measures{end+1}=S.brain.band(ib).absolute;
    labels{end+1}=['integrated_power_' S.brain.band(ib).label]; family{end+1}='Integrated power: bands x contrasts';
    measures{end+1}=S.brain.band(ib).deviation;
    labels{end+1}=['deviation_' S.brain.band(ib).label]; family{end+1}='Joint primary components';
end
for im=1:numel(measures)
    for ip=1:numel(measures{im}.pair)
        t=measures{im}.pair(ip); ci=sort(-t.ci); parts=strsplit(t.name,'_minus_');
        rows(end+1,:)={'UESTC',labels{im},[parts{2} '_minus_' parts{1}], ...
            -t.estimate,ci(1),ci(2),-t.t,t.p_perm,t.p_perm_fdr, ...
            -t.dz,family{im},t.df};
    end
end
writetable(cell2table(rows,'VariableNames',{'Dataset','Metric','Contrast','Estimate', ...
    'CI_low','CI_high','LMM_t','p_permutation','q_permutation','Cohen_dz','CorrectionFamily','LMM_df'}), ...
    fullfile(out,'primary_wholebrain_statistics.tsv'),'FileType','text','Delimiter','\t');
end
