function figure4_hznu_source(Z,out,model)
% Export the HZNU source tables associated with Figure 4.
if ~isfolder(out), mkdir(out); end
states=["Rest","Task"];
assert(numel(Z.R)==6 && all(arrayfun(@(x) nnz(x.eligible)==20,Z.R)));
Y=mean(cat(6,Z.R.brain_spectra),6);
names=["residual","fitted","deviation"];
prefix=["F4_","S14_"];
for k=1:3
    write_hznu_spectra(out,prefix(model)+names(k),Z.freq,Y(:,:,:,k,model),states);
end
end
