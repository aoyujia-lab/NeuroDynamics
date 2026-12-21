function [T,D] = figure3_hznu_matched(P,HZ)
% Duration-matched additive model on the physiology-adjusted data.
    root=HZ.out;
    P.data.replication_roi_psc=fileparts(HZ.complete);
    [S,f,peak]=hznu_matched_additive(P,fullfile(root,'matched_additive'));
    [T,D]=additive_statistics(S,f,peak,peak,"0.0172","HZNU");
    for family=unique(T.Family)',use=T.Family==family;T.BHq(use)=spm_P_FDR(T.P(use));end
    writetable(T,fullfile(root,'additive.tsv'),'FileType','text','Delimiter','\t');
    save(fullfile(root,'additive.mat'),'T','D');
    export_hznu_additive(D,T,fullfile(root,'matched_additive','source'));
    figure3_hznu_source(D,T,fullfile(root,'source_tables'));
end
