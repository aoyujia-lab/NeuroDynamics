function W = glasser_parcel_weights(atlas,wb)
weights = cell(1,2);
hemispheres = 'LR';
for h = 1:2
    name = sprintf('Q1-Q6_RelatedParcellation210.%s.CorticalAreas_dil_Colors.32k_fs_LR.dlabel.nii',hemispheres(h));
    labels = cifti_read(fullfile(atlas,'Glasser_Template',name),'wbcmd',wb);
    labels = double(labels.cdata(:));
    assert(isequal(unique(labels),(1:180)'),'Unexpected Glasser label order.');
    weights{h} = sparse(labels,1:numel(labels),1,180,numel(labels));
    weights{h} = weights{h}./sum(weights{h},2);
end
W = blkdiag(weights{:});
assert(isequal(size(W),[360 59412]),'Unexpected Glasser cortical mask dimensions.');
end
