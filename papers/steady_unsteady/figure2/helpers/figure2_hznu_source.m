function figure2_hznu_source(root,out,methods)
% Export the HZNU source tables associated with Figure 2.
if ~isfolder(out), mkdir(out); end
states=["Rest","Task"];
if any(methods=="GSR")
    load(fullfile(root,'controls','Run1_spectra.mat'),'curves');
    for k=1:size(curves,1)
        T=array2table([reshape(curves{k,3},[],1),reshape(curves{k,4},[],1),curves{k,5}'], ...
            'VariableNames',{'Hz','Mean','Low95','High95'});
        writetable(T,fullfile(out,"S5_"+curves{k,1}+"_"+states(curves{k,2})+".csv"));
    end
end
for method=methods
    file=fullfile(root,method,'figure2_raw_and_ple','frequency_supplement','replication_psc_run1_trimmed_results.mat');
    load(file,'replication','hznu_sessions');
    R=replication; H=hznu_sessions;
    assert(size(R.brain_psd,2)==24 && all(H.session_eligible,'all') && size(H.brain_psd,2)==20);
    write_hznu_spectra(out,method+"_Run1",R.freq,R.brain_psd,states);
    T=inputs(R.stats,1,"Full");
    writetable(T,fullfile(out,method+"_paired.csv"));
    windows=["Full","First","Middle","Last"];
    T=table();
    for run=1:6
        for w=1:size(H.session_stats,2)
            S=H.session_stats{run,w};
            T=[T;inputs(S,run,windows(w))]; %#ok<AGROW>
            if method=="GSR" && w==1
                b=S.brain.subject;
                ps=H.session_brain_psd(:,:,[1 run+1]);
                fit=reshape(b.background_level,1,20,2).*exp(-reshape(b.ple,1,20,2).*log(H.freq(:)/S.meta.reference_frequency));
                if run==1, delta=zeros(numel(H.freq),20,2); end
                delta=delta+cat(3,diff(ps,1,3),diff(ps-fit,1,3))/6;
            end
        end
    end
    writetable(T,fullfile(out,method+"_complete.csv"));
    if method=="GSR", write_hznu_spectra(out,"S4_difference",H.freq,delta,["Raw","Deviation"]); end
end
end

function T=inputs(S,r,w)
b=S.brain.subject;
n=size(b.ple,1);
T=array2table([repmat(r,n,1),(1:n)',b.background_level,b.ple,b.absolute(:,:,1),b.deviation(:,:,1)], ...
    'VariableNames',{'Run','Pair','RestLevel','TaskLevel','RestExponent','TaskExponent','RestPower','TaskPower','RestDeviation','TaskDeviation'});
T.Window=repmat(w,n,1);
end

