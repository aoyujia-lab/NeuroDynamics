function figureS2_coherence(root,base)
% Run from the paper directory after setup_paths. Input is the study data root.
if nargin==0, root=project_location('STEADY_UNSTEADY_DATA_ROOT',fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'data')); end
if nargin<2, base=fullfile(root,'Results','HZNU_MATLAB'); end
out=fullfile(root,'Results','S2_coherence_three_datasets');
C=params_main();
for name=["UESTC","HZNU","ZJU"]
    dest=fullfile(out,name);
    if ~isfolder(dest), mkdir(dest); end
    if name=="UESTC"
        source=fullfile(root,'roisignals0322_PSC');
        S=params_coherence(C);
        nt=290; nr=360; n=47; lengths=[290 290 290];
    else
        if name=="HZNU"
            source=fullfile(base,'paired','HZNU');
            R=params_hznu(); nt=350; n=24; lengths=[350 1174];
        else
            parent=fullfile(root,'Results','roisignals0322_PSC','figure2_raw_and_ple','replication_roi_psc');
            source=fullfile(project_location('STEADY_UNSTEADY_REPLICATION_PSC_ROOT',parent),'ZJU');
            R=params_zju(); nt=130; n=29; lengths=[150 130];
        end
        nr=R.nROI;
        S=struct;
        S.conditions={'Rest','Task'}; S.sessions=R.sessions;
        S.nfft=R.nfft; S.fs=1/R.TR;
        S.window_samples=nt*2/5; S.window=hamming(S.window_samples);
        S.starts=1:nt/5:nt-S.window_samples+1;
        f=(0:S.nfft/2)'*S.fs/S.nfft;
        S.frequency_index=find(f>=R.fit_range(1)&f<=R.fit_range(2));
        S.freq=f(S.frequency_index);
        [~,idx]=min(abs(S.freq-R.peak_frequency));
        S.band_index={idx+(-1:1)}; S.band_names={'1/58 Hz'};
        if name=="ZJU"
            S.band_index={find(S.freq>=R.low_range(1)&S.freq<=R.low_range(2)),idx+(-1:1)};
            S.band_names={'0.01-0.04 Hz','0.05 Hz'};
        end
    end
    subs=dir(fullfile(source,'sub-*'));
    if name=="UESTC", subs=uestc_cohort(subs,C); end
    assert(numel(subs)==n && numel(S.starts)==4);
    f=S.freq; nb=numel(S.band_names); nc=numel(S.conditions);
    brain=zeros(numel(f),n,nc); regional=zeros(nr,nb,n,nc);
    for i=1:n
        for c=1:nc
            file=fullfile(source,subs(i).name,S.sessions{c},'roisignals.mat');
            M=load(file,'roisignals_GSR');
            if name=="HZNU", assert(ismember('physio_design',who('-file',file))); end
            X=double(M.roisignals_GSR');
            assert(isequal(size(X),[lengths(c) nr]));
            starts=1;
            if name=="HZNU" && c==2, starts=[1 413 825]; end
            roi=zeros(numel(f),nr);
            for start=starts
                Y=detrend(X(start+(0:nt-1),:));
                tmp=coherence_welch_parcels(Y,S);
                assert(all(isfinite(tmp)&tmp>=-1e-10&tmp<=1+1e-10,'all'));
                if i==1 && start==1
                    % Independent Welch check against one parcel's complete set of edges.
                    ref=mscohere(repmat(Y(:,1),1,nr-1),Y(:,2:end),S.window,S.window_samples/2,S.nfft,S.fs);
                    assert(max(abs(mean(ref(S.frequency_index,:),2)-tmp(:,1)))<1e-9);
                end
                roi=roi+tmp/numel(starts);
            end
            brain(:,i,c)=mean(roi,2);
            for b=1:nb
                regional(:,b,i,c)=mean(roi(S.band_index{b},:),1)';
            end
        end
    end
    bands=reshape(mean(regional,1),nb,n,nc);
    B=frequency_resampling_values(bands,1:nb,S.conditions);
    B.ci=reshape(B.ci,nb,[],2);
    B.q=parcel_map_fdr(B.p_perm(:),numel(B.p_perm));
    L=frequency_resampling_values(reshape(regional,[],n,nc),1:nr*nb,S.conditions);
    L.q=parcel_map_fdr(L.p_perm,nr);
    F=struct('raw',frequency_resampling_values(brain,f,S.conditions));
    F=frequency_ple_clusters(F,{brain},struct('seed',1,'n_perm',10000,'forming_alpha',.05,'cluster_alpha',.05));
    A=F.raw;
    [Band,Contrast]=ndgrid(string(S.band_names),string(B.contrast_names));
    T=[table(Band(:),Contrast(:),'VariableNames',{'Band','Contrast'}),effects(B)];
    disp(name);disp(T);
    write(T,dest,'whole_brain');
    [parcel,band,contrast]=ndgrid(1:nr,string(S.band_names),string(B.contrast_names));
    write([table(parcel(:),band(:),contrast(:),'VariableNames',{'Parcel','Band','Contrast'}),effects(L)],dest,'regional');
    [freq,contrast]=ndgrid(f,string(A.contrast_names));
    A.q=nan(size(A.t));
    T=[table(freq(:),contrast(:),'VariableNames',{'Hz','Contrast'}),effects(A)];
    T.Q_BH=[]; T.P_ClusterFWER=A.cluster_p(:); T.SignificantCluster=A.cluster_mask(:);
    write(T,dest,'frequency');
    [band,subject,condition]=ndgrid(string(S.band_names),1:n,string(S.conditions));
    write(table(subject(:),condition(:),band(:),bands(:),'VariableNames',{'ParticipantIndex','Condition','Band','MSC'}),dest,'participant_bands');
    for c=1:nc
        [avg,lo,hi]=bootstrap_mean(brain(:,:,c),10000,1);
        write(table(f,avg,lo,hi,'VariableNames',{'Hz','Mean','Low','High'}),dest,S.conditions{c});
    end
    save(fullfile(dest,'coherence.mat'),'S','brain','regional','bands','B','L','F');
end
end

function T=effects(S)
T=table(S.estimate(:),reshape(S.ci(:,:,1),[],1),reshape(S.ci(:,:,2),[],1),S.t(:),S.dz(:),S.p_perm(:),S.q(:),S.df(:), ...
    'VariableNames',{'DeltaMSC','CI95Low','CI95High','LMM_t','Cohen_dz','P_Permutation','Q_BH','LMM_df'});
end

function write(T,dest,name)
writetable(T,fullfile(dest,string(name)+".tsv"),'FileType','text','Delimiter','\t');
end
