function S = update_S(S_v, Z, omega, lambda1, lambda2)
%UPDATE_S 此处显示有关此函数的摘要
%   此处显示详细说明
V = length(Z);
n = size(Z{1},1);
H = zeros(n,n);
for v = 1:V
    H = H + omega(v) * S_v{v};
end
% Compute Qij = lambda2 * sum_v Zhat_v_ij - 2*lambda1*H_ij,
% where Zhat_v_ij = || z_i^(v) - z_j^(v) ||^2
Q = zeros(n,n);
for v = 1:V
    Zv = Z{v}; % n x n, columns correspond to z_i
    % compute pairwise squared distances between columns of Zv
    ZvT = Zv'; % n x n
    D = pdist2(ZvT, ZvT, 'squaredeuclidean'); % n x n
    Q = Q + D;
end
Q = lambda2 * Q - 2 * lambda1 * H;
% for i = 1:n
%     U(i,:) = -(Q(i,:))/(2*lambda1) ;
% end
Ou = - Q / (2 * lambda1);
S = SimplexProj(Ou);
end
function Xx = SimplexProj(Yy)
[N,D] = size(Yy);
Xx = sort(Yy,2,'descend');
Xtmp = (cumsum(Xx,2)-1)*diag(sparse(1./(1:D)));
Xx = max(bsxfun(@minus,Yy,Xtmp(sub2ind([N,D],(1:N)',sum(Xx>Xtmp,2)))),0);
end

