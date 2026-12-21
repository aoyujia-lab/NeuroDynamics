function [stats,regional] = figure3_analysis(section,options)
% The UESTC model and its BH families are shared by both entries.
supplement = section=="supplement";
[P,C]=figure_setup();
out=fullfile(P.results.figure_data,'Figure3','Main');
supp=fullfile(P.results.figure_data,'Figure3','Supplement');
panels=fullfile(P.results.panels,'Figure3');
if supplement, folder=supp; else, folder=out; end
if ~isfolder(folder), mkdir(folder); end
primary=fullfile(P.results.revision,'figure2_raw_and_ple','figure1_uestc_raw_and_ple_results.mat');
if ~isfile(primary), figure2_main(Plot=false); end

%% UESTC. Add fitted responses to measured Rest in the time domain.
R=uestc_additive(P,C,fullfile(panels,'Supplement','Figure3_control'),options.Recalculate,supplement && options.Plot,supplement);
if supplement
    source=fullfile(P.results.revision,'additive_null_supplement','absolute_figure3_recorded_onsets');
    copy_figure_tables(source,fullfile(supp,'Figure3_control'),"*.tsv");
    copy_figure_tables(fullfile(source,'ple'),fullfile(supp,'Figure3_control'),"ple_statistics.tsv");
    surrogate=squeeze(R.null.band_change(3,:,:))';
    write(array2table(surrogate,'VariableNames',{'Steady','Unsteady'}),supp,'surrogate_200');
end

f=R.freq(:);
masks=false(numel(f),4);
for k=1:4, masks(R.bands{k},k)=true; end
peak=any(masks(:,1:2),2);
bands={[3 1 2],[3 4]};
labels=["0.083","0.125","LF","Broad"];
tasks=["Steady","Unsteady"];
stats=table();
regional=table();
for k=1:2
    S=cat(3,R.empirical.power(:,:,1),R.additive.power(:,:,k+1),R.empirical.power(:,:,k+1));
    [T,spec(k)]=additive_statistics(S,f,peak,masks(:,bands{k}),labels(bands{k}),"UESTC "+tasks(k));
    stats=[stats;T];
    % A separate BH family for each map of 360 parcel differences.
    D=R.low_difference(:,:,k);
    A=paired_resampling(D',10000,1);
    nr=size(D,2);
    regional=[regional;table(repmat(tasks(k),nr,1),(1:nr)',A.estimate,A.t,A.p_perm, ...
        spm_P_FDR(A.p_perm),'VariableNames',{'Condition','Parcel','MeanDifference','PairedT','P','BHq'})];
end
if ~supplement, write(regional,out,'regional_360'); end

%% HZNU. Average eligible runs within each participant.
if supplement
    [T,spec(3)]=figure3_hznu_matched(P,options.HZ);
    stats=[stats;T];
end

stats.BHq=nan(height(stats),1);
for family=unique(stats.Family)'
    use=stats.Family==family;
    stats.BHq(use)=spm_P_FDR(stats.P(use));
end
effects=stats(stats.Pair=="Task - Model" & stats.Dataset~="HZNU" & stats.Scale~="Fractional",:);
if ~supplement
    write(effects,out,'effect_sizes');
    if options.Plot
        draw_figure3(spec,stats,regional,effects,[],[],R.example,panels,section);
    end
    return
end
write(stats,supp,'additive_statistics');

%% S13D. Replace the two peaks and solve for the required low-band reduction.
[scan,summary,contrasts]=peak_replacement(spec(1).raw(:,:,1),spec(1).raw(:,:,3), ...
    peak,masks(:,3),f(2)-f(1));
write(scan,supp,'peak_replacement_curve');
write(summary,supp,'peak_replacement_reduction');
write(contrasts,supp,'peak_replacement_contrasts');
if options.Plot
    draw_figure3(spec,stats,regional,effects,scan,summary,R.example,panels,section);
end
end

function write(T,out,name)
writetable(T,fullfile(out,[name '.tsv']),'FileType','text','Delimiter','\t');
end
