function T=figureS2_hznu_runs(root,base)
% After setup_paths and figureS2_coherence, use the complete HZNU cohort.
if nargin==0, root=project_location('STEADY_UNSTEADY_DATA_ROOT',fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'data')); end
if nargin<2, base=fullfile(root,'Results','HZNU_MATLAB'); end
out=fullfile(root,'Results','S2_coherence_three_datasets','HZNU');
source=fullfile(base,'complete','HZNU');
subs=dir(fullfile(source,'sub-*'));
paired=dir(fullfile(base,'paired','HZNU','sub-*'));
[ok,idx]=ismember({subs.name},{paired.name});
assert(all(ok)&&numel(subs)==20&&numel(paired)==24);
M=load(fullfile(out,'coherence.mat'),'S','bands');
S=M.S;
S.frequency_index=S.frequency_index(S.band_index{1});
S.freq=S.freq(S.band_index{1});
assert(isequal(S.frequency_index(:)',35:37)&&numel(S.starts)==4);
v=zeros(20,7);
for i=1:20
    for j=1:7
        file=fullfile(source,subs(i).name,sprintf('ses-%d',j),'roisignals.mat');
        A=load(file,'roisignals_GSR','physio_design');
        X=double(A.roisignals_GSR');
        assert(isfield(A,'physio_design')&&isequal(size(X),[350+824*(j>1),360]));
        starts=1;
        if j>1, starts=[1 413 825]; end
        for k=starts
            Y=detrend(X(k+(0:349),:));
            r=coherence_welch_parcels(Y,S);
            v(i,j)=v(i,j)+mean(r,'all')/numel(starts);
        end
    end
end
assert(max(abs(v(:,1:2)-squeeze(M.bands(1,idx,:))),[],'all')<1e-11);
assert(all(v>0&v<1,'all'));
% Six separate paired two-condition LMMs with the same participants.
B=frequency_resampling_values(cat(3,repmat(v(:,1)',6,1),v(:,2:7)'),1:6,{'Rest','Task'});
q=parcel_map_fdr(B.p_perm,6);
T=table((1:6)',repmat(20,6,1),repmat(mean(v(:,1)),6,1),mean(v(:,2:7))',B.estimate,B.ci(:,:,1),B.ci(:,:,2),B.t,B.dz,B.p_perm,q,...
 'VariableNames',{'Run','N','Rest','Task','DeltaMSC','CI95Low','CI95High','LMM_t','Cohen_dz','P_Permutation','Q_BH'});
T.LMM_df=B.df;
V=array2table([idx(:),v],'VariableNames',{'PairedIndex','Rest','Run1','Run2','Run3','Run4','Run5','Run6'});
writetable(T,fullfile(out,'six_runs.tsv'),'FileType','text','Delimiter','\t');
writetable(V,fullfile(out,'six_runs_participants.tsv'),'FileType','text','Delimiter','\t');
end
