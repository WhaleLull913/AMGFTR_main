function Xx = SimplexProj(Yy)
[N,D] = size(Yy);
Xx = sort(Yy,2,'descend');
Xtmp = (cumsum(Xx,2)-1)*diag(sparse(1./(1:D)));
Xx = max(bsxfun(@minus,Yy,Xtmp(sub2ind([N,D],(1:N)',sum(Xx>Xtmp,2)))),0);
end