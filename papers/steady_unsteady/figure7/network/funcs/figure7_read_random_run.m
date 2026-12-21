function bold = figure7_read_random_run(file,seed,condition,input)
% Validate the saved configuration before using its paired time series.
Z = load(file,'B','seed','k');
assert(Z.seed==seed && Z.k==condition && isequal(Z.B.input,input) && ...
    Z.B.info.complete && Z.B.info.valid && isequal(size(Z.B.bold),[290 360]) && ...
    all(isfinite(Z.B.bold),'all'),'Invalid S20 checkpoint: %s',file);
bold = Z.B.bold;
end
