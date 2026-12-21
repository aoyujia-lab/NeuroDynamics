function export_hznu_additive(D,T,out)
% Participant columns retain the same ordering across all six source tables.
if ~isfolder(out), mkdir(out); end
assert(isequal(size(D.raw),[1001 20 3]) && height(T)==15 && all(T.N==20));
states=["Rest","Model","Task"];
for field=["raw","fit","dev","fraction"]
    prefix="S12_";
    if field=="fraction", prefix="S13_"; end
    A=table(D.f(:),'VariableNames',{'Hz'});
    Y=D.(field);
    for k=1:3
        A=[A array2table(Y(:,:,k),'VariableNames',states(k)+"_"+(1:20))]; %#ok<AGROW>
    end
    write(A,prefix+field,out);
end
write(T(T.Scale~="Fractional",:),"additive",out);
write(T(T.Scale=="Fractional",:),"HZNU_fractional_tests",out);
end

function write(A,name,out)
writetable(A,fullfile(out,name+".tsv"),'FileType','text','Delimiter','\t');
end
