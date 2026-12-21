function stats = figure7_spatial_agreement(options)
% Figure 7: fixed-gain spatial agreement without fitting to human data.
arguments
    options.JointResults (1,1) string = ""
    options.RoiRoot (1,1) string = ""
    options.OutputDirectory (1,1) string = ""
end
paper=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(paper);
setup_paths();
P=project_paths('roisignals0322_PSC');
folder=fullfile(paper,'figure7','network');
file=options.JointResults;
if file=="", file=joint_simulation_file(P); end
if isfolder(file), file=fullfile(file,'figure6_joint_intensity_results.mat'); end
assert(isfile(file),'Missing joint simulation archive: %s',file);
D=load(file,'J','SC','plan','F','status');
J=D.J;
assert(isequal(D.F.seeds(:),(1:20)') && all(D.status==1,'all') && ...
    all(J.SC==1 & J.InputSet==1),'Expected the complete empirical 20-seed sweep.');
% Match atlas names before subsetting in structural-connectivity order.
A=readtable(fullfile(folder,'Glasser360_CABNP_networks.tsv'),'FileType','text','Delimiter','\t','TextType','string');
C=load(fullfile(folder,'averageConnectivity_Fpt.mat'),'parcelIDs');
[ok,index]=ismember(string(C.parcelIDs(:)),regexprep(A.GlasserLabel,'_ROI$',''));
assert(all(ok) && numel(unique(index))==360);
other=find(~ismember(A.CABNPNetwork(index),["Visual1","Visual2","Somatomotor"]));
assert(numel(other)==261 && isequal(other,setdiff((1:360)',D.SC.input_ids{1}(:))));
order=A.ROI(index(other));
assert(numel(unique(order))==261 && all(ismember(order,1:360)));
roi=options.RoiRoot;
if roi=="", roi=P.data.roisignals; end
subs=dir(fullfile(roi,'sub-*'));
subs=uestc_cohort(subs([subs.isdir]),params_main());
% Session order: Rest, Steady, Unsteady. Three bins per stimulus band.
emp=zeros(261,2,3,47);
for i=1:47
    for t=1:3
        R=load(fullfile(roi,subs(i).name,sprintf('ses-%d',t),'roisignals.mat'),'roisignals_GSR');
        Y=detrend(double(R.roisignals_GSR(order,:))');
        assert(size(Y,1)==290);
        den=2*abs(fft(Y,512)).^2/(.5*290);
        emp(:,:,t,i)=[sum(den(85:87,:));sum(den(128:130,:))]'/1024;
    end
end
ix=find(abs(J.Alpha-.5)<1e-9 & abs(J.Beta-.25)<1e-9 & ...
    abs(J.R0-.56)<1e-9 & abs(J.InputAmplitude-.25)<1e-9);
[~,ord]=sort(J.Protocol(ix));
ix=ix(ord);
assert(isequal(J.Protocol(ix),[2;3]),'Missing or ambiguous default jobs.');
base=D.plan.baseline(ix);
assert(all(base==base(1)) && J.Protocol(base(1))==1 && J.InputAmplitude(base(1))==0);
idx=[base(1);ix(:)];
arc=matfile(file);
assert(isequal(size(arc,'power_roi'),[2 360 height(J) 20]));
sim=zeros(261,2,3,20);
for j=1:3
    tmp=arc.power_roi(:,:,idx(j),1:20);
    sim(:,:,j,:)=permute(tmp(:,other,:,:),[2 1 3 4]);
end
assert(all(isfinite(emp) & emp>0,'all') && all(isfinite(sim) & sim>0,'all'));
% Compute within-person or within-seed log changes before averaging.
E=reshape(log(emp(:,:,2:3,:)./emp(:,:,1,:)),261,4,47);
V=reshape(log(sim(:,:,2:3,:)./sim(:,:,1,:)),261,4,20);
stream=RandStream('mt19937ar','Seed',1);
human=weights(stream,47);
model=weights(stream,20);
results=zeros(4,3);
for k=1:4
    x=centeredRanks(squeeze(E(:,k,:)),human);
    y=centeredRanks(squeeze(V(:,k,:)),model);
    rho=sum(x.*y)./sqrt(sum(x.^2).*sum(y.^2));
    assert(all(isfinite(rho)),'Undefined spatial correlation.');
    results(k,:)=[rho(1),prctile(rho(2:end),[2.5 97.5])];
end
stats=table(["Steady";"Steady";"Unsteady";"Unsteady"],repmat([1/12;1/8],2,1), ...
    results(:,1),results(:,2),results(:,3),'VariableNames', ...
    {'Condition','Hz','Spearman_rho','CI95_low','CI95_high'});
out=options.OutputDirectory;
if out=="", out=fullfile(P.results.figure_data,'Figure7','Main'); end
if ~isfolder(out), mkdir(out); end
writetable(stats,fullfile(out,'spatial_agreement.tsv'),'FileType','text','Delimiter','\t');
end

function W=weights(stream,n)
draw=randi(stream,n,n,10000);
W=sparse(draw(:),repelem((1:10000)',n),1,n,10000)/n;
end

function ranks=centeredRanks(data,W)
% Column 1 is the original map. Re-rank each bootstrap mean map.
ranks=tiedrank([mean(data,2),data*W]);
ranks=ranks-mean(ranks,1);
end
