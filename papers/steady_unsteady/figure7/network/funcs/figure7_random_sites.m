function [mask,sites,base] = figure7_random_sites()
% Reproduce the S20 layouts in structural-matrix order with local RNG streams.
folder = fileparts(fileparts(mfilename('fullpath')));
A = readtable(fullfile(folder,'Glasser360_CABNP_networks.tsv'), ...
    'FileType','text','Delimiter','\t','TextType','string');
S = load(fullfile(folder,'averageConnectivity_Fpt.mat'),'parcelIDs');
ids = string(S.parcelIDs(:));
[ok,order] = ismember(ids,erase(A.GlasserLabel,"_ROI"));
assert(all(ok) && numel(unique(order))==360,'Check atlas alignment.');
A = A(order,:);
source = ["Visual1","Visual2","Somatomotor","Cingulo-Opercular", ...
    "Dorsal-Attention","Language","Frontoparietal","Auditory","Default", ...
    "Posterior-Multimodal","Ventral-Multimodal","Orbito-Affective"];
target = ["VIS","VIS","SMN","CON","DAN","LAN","FPN","AUD","DMN","MMN","MMN","ORA"];
[ok,index] = ismember(A.CABNPNetwork,source);
assert(all(ok),'Unknown CAB-NP network.');
net = reshape(target(index),[],1);
base = ismember(net,["VIS","SMN"]);
hem = A.Hemisphere;
assert(nnz(base & hem=="L")==49 && nnz(base & hem=="R")==50);
mask = false(360,20);
for seed = 1:20
    stream = RandStream('mt19937ar','Seed',9200+seed);
    for h = ["L","R"]
        candidates = find(hem==h);
        draw = randperm(stream,numel(candidates),nnz(base & hem==h));
        mask(candidates(draw),seed) = true;
    end
end
assert(all(sum(mask,1)==99) && size(unique(mask','rows'),1)==20);
[row,seed] = find(mask);
sites = table(seed,9200+seed,row,ids(row),hem(row),net(row),double(base(row)), ...
    'VariableNames',{'NoiseSeed','SiteSeed','MatrixIndex','Parcel','Hemisphere','Network','Also_VIS_SMN'});
end
