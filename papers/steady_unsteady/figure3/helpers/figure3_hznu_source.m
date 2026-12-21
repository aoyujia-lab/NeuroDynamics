function figure3_hznu_source(D,T,out)
% Export the HZNU source tables associated with Figure 3.
if ~isfolder(out), mkdir(out); end
export_hznu_additive(D,T,out);
for key=["raw","fit","dev","fraction"]
    prefix="S12_";
    if key=="fraction", prefix="S13_"; end
    write_hznu_spectra(out,prefix+key,D.f,D.(key),["Rest","Model","Task"]);
end
end
