function q = parcel_map_fdr(p,nROI)
% Each consecutive block of nROI p values is one map (parcel varies fastest).
assert(nROI > 0 && mod(size(p,1),nROI)==0,'Incomplete set of parcels.');
maps = reshape(p,nROI,[]);
adj = nan(size(maps));
for j = 1:size(maps,2)
    ids = find(~isnan(maps(:,j)));
    if isempty(ids), continue; end
    [v,order] = sort(maps(ids,j));
    assert(all(v>=0 & v<=1),'Invalid parcel p value.');
    n = numel(v);
    adj(ids(order),j) = min(1,cummin(v.*n./(1:n)','reverse'));
end
q = reshape(adj,size(p));
end
