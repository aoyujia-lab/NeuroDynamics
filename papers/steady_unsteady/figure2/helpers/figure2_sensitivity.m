function figure2_sensitivity(method,HZ,options)
% S8–9 use Welch spectra. S10–11 use spike regression before the periodogram.
arguments
    method (1,1) string {mustBeMember(method,["Welch","Spike"])}
    HZ (1,1) struct
    options.Recalculate (1,1) logical = false
    options.Plot (1,1) logical = true
end
figure2_main(Method=method,Recalculate=options.Recalculate,Plot=options.Plot);
[P,C]=figure_setup();
C.psd.method=method;
P.results.revision=[P.results.revision '_' char(method)];
group=method+"_Replication";
panels=fullfile(P.results.panels,'Figure2','Supplement',group);
figure2_replication(P,C,panels,options.Recalculate,options.Plot,HZ);
source=fullfile(P.results.revision,'figure2_raw_and_ple','frequency_supplement');
out=fullfile(P.results.figure_data,'Figure2','Supplement',group);
copy_figure_tables(source,out,"replication_*.tsv");
copy_figure_tables(fullfile(source,'HZNU'),fullfile(out,'HZNU'),"HZNU_task_sessions_statistics.tsv");
end
