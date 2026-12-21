function [stats,selection] = figure7_heldout_validation(options)
% Legacy comparison only. Use figure7_spatial_agreement for the paper.
% Select on discovery Steady maps only. Freeze all choices before evaluation.
arguments
    options.JointResults (1,1) string = ""
    options.RoiRoot (1,1) string = ""
    options.SplitFile (1,1) string = ""
    options.DrawFile (1,1) string = ""
    options.Plot (1,1) logical = true
    options.NewDraws (1,1) logical = false
    options.Seed (1,1) double {mustBeInteger,mustBeNonnegative} = 1702
end
paper = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(paper);
setup_paths();
P = project_paths('roisignals0322_PSC');
file = options.JointResults;
if file=="", file=joint_simulation_file(P); end
if isfolder(file), file=fullfile(file,'figure6_joint_intensity_results.mat'); end
roi = options.RoiRoot;
if roi=="", roi=P.data.roisignals; end
split = options.SplitFile;
if split==""
    split=fullfile(paper,'figure7','inputs','figure7_split.tsv');
end
D = load(file,'J','F','SC','status','plan','power_roi');
J = D.J;
assert(height(J)==1932 && all(J.SC==1 & J.InputSet==1) && ...
    isequal(D.F.seeds(:),(1:20)') && all(D.status==1,'all') && ...
    isequal(size(D.power_roi),[2 360 1932 20]),'Expected the completed 20-seed joint sweep.');
[order,other] = atlas_order(fullfile(paper,'figure7','network'));
assert(isequal(other(:),setdiff((1:360)',D.SC.input_ids{1}(:))),'Network assignment mismatch.');
[emp,discovery,test] = empirical(roi,split,order(other));
base = D.plan.baseline;
assert(all(J.Protocol(base)==1 & J.InputAmplitude(base)==0) && ...
    isequal(J{base,1:3},J{:,1:3}),'Rest jobs must match each gain setting.');
% Axes are parcel, band, job and simulation seed. Take logs before averaging.
power = permute(log(max(realmin,D.power_roi(:,other,:,:))),[2 1 3 4]);
maps = power-power(:,:,base,:);
clear D power
target = mean(emp(:,:,1,discovery),4);
score = reshape(mean((mean(maps,4)-target).^2,[1 2]),[],1);
assert(all(isfinite(score)));
labels = ["Fixed default";"Input only";"Gain only";"Gain × input"];
sameGain = all(abs(J{:,1:3}-[.5 .25 .56])<1e-12,2);
sameInput = abs(J.InputAmplitude-.25)<1e-12;
mask = [sameGain & sameInput,sameGain,sameInput,true(height(J),1)];
jobs = zeros(2,4);
parts = cell(4,1);
for f = 1:4
    pool = find(J.Protocol==2 & J.InputAmplitude>0 & mask(:,f));
    [~,best] = min(score(pool));
    jobs(1,f) = pool(best);
    jobs(2,f) = find(J.Protocol==3 & all(J{:,1:4}==J{pool(best),1:4},2));
    parts{f} = [table(repmat(labels(f),numel(pool),1),pool,score(pool),pool==pool(best), ...
        'VariableNames',{'Family','SteadyJob','DiscoveryMSE','Selected'}),J(pool,1:4)];
end
selection = vertcat(parts{:});
pred = reshape(maps(:,:,jobs(:),:),261,2,2,4,20);
if options.NewDraws
    stream = RandStream('mt19937ar','Seed',options.Seed);
    draws.participants = randi(stream,24,2000,24);
    draws.seeds = randi(stream,20,2000,20);
else
    source = options.DrawFile;
    if source=="", source=fullfile(paper,'figure7','inputs','figure7_draws.mat'); end
    draws = load(source);
end
assert(isequal(size(draws.participants),[2000 24]) && isequal(size(draws.seeds),[2000 20]));
stats = compare(emp(:,:,:,test),pred,draws,labels,jobs);
out = fullfile(P.results.figure_data,'Figure7','Supplement','Held_out');
if ~isfolder(out), mkdir(out); end
writetable(selection,fullfile(out,'heldout_selection.tsv'),'FileType','text','Delimiter','\t','Encoding','UTF-8');
writetable(stats,fullfile(out,'heldout_statistics.tsv'),'FileType','text','Delimiter','\t','Encoding','UTF-8');
if options.Plot
    draw(stats,fullfile(P.results.panels,'Figure7','Supplement','Held_out'));
end
end

function [order,other] = atlas_order(folder)
A = readtable(fullfile(folder,'Glasser360_CABNP_networks.tsv'),'FileType','text', ...
    'Delimiter','\t','TextType','string');
C = load(fullfile(folder,'averageConnectivity_Fpt.mat'),'parcelIDs');
[ok,index] = ismember(string(C.parcelIDs(:)),regexprep(A.GlasserLabel,'_ROI$',''));
assert(all(ok) && numel(unique(index))==360);
order = A.ROI(index);
other = find(~ismember(A.CABNPNetwork(index),["Visual1","Visual2","Somatomotor"]));
assert(numel(other)==261 && isequal(sort(order),(1:360)'));
end

function [maps,disc,test] = empirical(roi,split,order)
T = readtable(split,'FileType','text','Delimiter','\t','TextType','string');
% The distributed split only stores positions in the ordered 47-person cohort.
if ismember('CohortIndex',T.Properties.VariableNames)
    subjects=uestc_cohort(dir(fullfile(roi,'sub-*')),params_main());
    T.Subject=reshape(string({subjects(T.CohortIndex).name}),[],1);
end
disc = find(T.Discovery==1);
test = find(T.HeldOut==1);
assert(height(T)==47 && numel(unique(T.Subject))==47 && numel(disc)==23 && ...
    numel(test)==24 && isempty(intersect(disc,test)),'Unexpected discovery/test split.');
bins = round(1024./[12;8])+1+(-1:1);
power = zeros(261,2,3,47);
for i = 1:47
    for task = 1:3
        S = load(fullfile(roi,T.Subject(i),sprintf('ses-%d',task),'roisignals.mat'),'roisignals_GSR');
        x = detrend(double(S.roisignals_GSR(order,:))',1);
        assert(size(x,1)==290 && all(isfinite(x),'all'));
        % Rectangular one-sided density at interior bins only, Fs = 0.5 Hz.
        density = 2*abs(fft(x,512,1)).^2/(.5*size(x,1));
        for b = 1:2
            power(:,b,task,i) = sum(density(bins(b,:),:),1)'/1024;
        end
    end
end
logs = log(max(power,realmin));
maps = logs(:,:,2:3,:)-logs(:,:,1,:);
end

function T = compare(emp,pred,draws,labels,jobs)
% Use the same participant and seed draws for every family, task and band.
B = size(draws.seeds,1);
mse = zeros(B+1,16); rho = mse;
for i = 1:B+1
    if i==1
        subjects=1:24; seeds=1:20;
    else
        subjects=draws.participants(i-1,:); seeds=draws.seeds(i-1,:);
    end
    e = reshape(mean(emp(:,:,:,subjects),4),261,4);
    x = reshape(mean(pred(:,:,:,:,seeds),5),261,16);
    mse(i,:) = mean((x-repmat(e,1,4)).^2,1);
    a = centered_ranks(x);
    b = repmat(centered_ranks(e),1,4);
    rho(i,:) = sum(a.*b,1)./sqrt(sum(a.^2,1).*sum(b.^2,1));
end
difference = repmat(mse(:,5:8),1,4)-mse;
delta = difference(1,:)';
half = percentile(max(abs(difference(2:end,:)-difference(1,:)),[],2),.95);
same = repelem(all(jobs==jobs(:,2),1)',4);
width = half*double(~same);
ci = percentile(mse(2:end,:),[.025;.975]);
rc = percentile(rho(2:end,:),[.025;.975]);
family = repelem(labels,4);
task = repmat(["Steady";"Steady";"Unsteady";"Unsteady"],4,1);
band = repmat(["0.083 Hz";"0.125 Hz"],8,1);
n = ones(16,1);
T = table(family,task,band,repelem(jobs(:),2),mse(1,:)',ci(1,:)',ci(2,:)', ...
    delta,delta-width,delta+width,same,rho(1,:)',rc(1,:)',rc(2,:)',261*n,23*n,24*n,20*n, ...
    'VariableNames',{'Family','Condition','Band','Job','MSE','MSE_CI_low','MSE_CI_high', ...
    'InputOnlyMinusModelMSE','Simultaneous_CI_low','Simultaneous_CI_high', ...
    'SameConfigurationAsInputOnly','Spearman','Rho_CI_low','Rho_CI_high','Parcels', ...
    'DiscoverySubjects','HeldOutSubjects','SimulationSeeds'});
end

function ranks = centered_ranks(x)
[values,idx] = sort(x,1);
[n,m] = size(x);
scores = repmat((1:n)',1,m);
for j = find(any(diff(values,1,1)==0,1))
    groups = cumsum([1;diff(values(:,j))~=0]);
    mid = accumarray(groups,(1:n)',[],@mean);
    scores(:,j) = mid(groups);
end
ranks = zeros(n,m);
ranks(idx+(0:m-1)*n) = scores;
ranks = ranks-(n+1)/2;
end

function y = percentile(x,p)
% Linear interpolation at the fractional order statistic 1 + (N-1)p.
y = nan(numel(p),size(x,2));
for j = 1:size(x,2)
    v = sort(x(isfinite(x(:,j)),j));
    if isempty(v), continue; end
    t = 1+(numel(v)-1)*p(:);
    y(:,j) = v(floor(t))+(t-floor(t)).*(v(ceil(t))-v(floor(t)));
end
end

function draw(T,out)
if ~isfolder(out), mkdir(out); end
colors = [36 93 165;182 70 39]/255;
keep = T.Family~="Input only";
span = max(T.Simultaneous_CI_high)-min(T.Simultaneous_CI_low);
limits = [min(T.Simultaneous_CI_low) max(T.Simultaneous_CI_high)]+[-1 1]*.06*span;
tasks = ["Steady","Unsteady"];
for k = 1:2
    A = T(keep & T.Condition==tasks(k),:);
    fig = figure('Visible','off','Color','w','Position',[100 100 580 310]);
    clean = onCleanup(@() close(fig));
    ax = axes(fig);
    errorbar(ax,A.InputOnlyMinusModelMSE,(1:6)',A.Simultaneous_CI_high-A.InputOnlyMinusModelMSE, ...
        'horizontal','o','LineWidth',1.3,'Color',colors(k,:),'MarkerFaceColor',colors(k,:));
    xline(ax,0,':');
    set(ax,'Box','off','YDir','reverse','YTick',1:6,'YTickLabel',A.Family+" | "+A.Band, ...
        'YLim',[.45 6.55],'XLim',limits);
    xlabel(ax,'Input-only MSE minus model MSE'); title(ax,tasks(k));
    exportgraphics(ax,fullfile(out,tasks(k)+"_MSE.png"),'Resolution',600);
    clear clean
end
end
