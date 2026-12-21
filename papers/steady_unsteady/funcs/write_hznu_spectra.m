function write_hznu_spectra(out,key,f,x,states)
% Write one spectrum per condition and participant on a shared grid.
T=table(f(:),'VariableNames',{'Hz'});
for j=1:numel(states)
    T=[T array2table(x(:,:,j),'VariableNames',states(j)+"_"+(1:size(x,2)))]; %#ok<AGROW>
end
writetable(T,fullfile(out,key+".csv"));
end


