function figure2_hznu_spectra(HZ,C,replication,hznu_sessions,stats)
% Preserve the single-dataset archive for source export and matched-window checks.
label = string(C.psd.method);
if label=="periodogram"
    if C.data.GSR, label="GSR"; else, label="noGSR"; end
end
base=fullfile(HZ.out,label,'figure2_raw_and_ple','frequency_supplement');
if ~isfolder(base), mkdir(base); end
save(fullfile(base,'replication_psc_run1_trimmed_results.mat'),'replication','hznu_sessions','-v7.3');
writetable(stats(string(stats.Dataset)=="HZNU",:), ...
    fullfile(base,'replication_wholebrain_statistics_joint_FDR.tsv'),'FileType','text','Delimiter','\t');
write_hznu_session_tables(hznu_sessions,fullfile(base,'HZNU'));
end
