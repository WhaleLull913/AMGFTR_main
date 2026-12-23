function [Z,S,obj] = AMGFTR_main(X,lambda1,lambda2,lambda3)
%此处显示有关此函数的摘要
%   Input:
%X: cell array, {X^(1), X^(2), ..., X^(V)}
%            X^(v) is d_v x n matrix
%            - lambda1: 多图融合权重
%            - lambda2: 图学习权重
%            - lambda3: 张量核范数权重
%% 初始化
V = length(X);  % 视图数
n = size(X{1}, 2);  % 样本数
maxIter = 100;
loss_c = 1;
mu = 1;
rho = 1.5;
mu_max = 1e6;
S_v = cell(1, V);  %创建 1×V 的 cell 数组
S = zeros(n, n);  % 预计算 S_v 和 初始化 S
for v=1:V
    S_v{v} = compute_Sv(X{v});
    S = S + S_v{v};
end
S = S / V;         

for v = 1:V
    Z{v} = eye(n, n);
    E{v} = zeros(size(X{v}));
    G{v} = zeros(n, n);
    Lambda{v} = zeros(size(X{v}));     % Λ^(v)
    Phi{v} = zeros(n, n);              % Φ^(v)
    XtX{v} = X{v}'*X{v};
end
omega = ones(V, 1) / V;
obj = [];

%% compute graph Laplacian
Ssym = (S + S')/2;
deg = sum(Ssym,2);
LS = diag(deg) - Ssym;   % graph Laplacian

for iter = 1:maxIter
    %% Update E^(v) for each view
    for v = 1:V
        E{v} = update_Ev(X{v}, Z{v}, Lambda{v}, mu);
    end
    %% Update Z^(v) for each view
    for v = 1:V
        Z{v} = update_Zv(X{v}, XtX{v}, E{v},G{v},LS, Lambda{v},Phi{v}, lambda2, mu);
    end
    
    %% Update S (Algorithm 1)
    S = update_S(S_v, Z, omega, lambda1, lambda2);
    Ssym = (S + S')/2;
    LS = diag(sum(Ssym, 2)) - Ssym;
    
    %% Update omega
    omega = update_omega(S, S_v);
    
    %% Update G (tensor nuclear norm, Eq. 11)
    % 准备输入张量 (当前维度: n x n x V)
    Z_tensor = cat(3, Z{:,:}); %将 cell 中每个 n×n 的矩阵沿第3维拼接成 n×n×V
    Phi_tensor = cat(3, Phi{:,:});
    % 旋转，将维度从 [n, n, V] 变为 [n, V, n]
    Input_Tensor = Z_tensor + Phi_tensor / mu;
    Input_Rotated = permute(Input_Tensor, [1, 3, 2]);
    [G_Rotated,~,~] = prox_tnn(Input_Rotated,lambda3/mu);
    G_tensor = permute(G_Rotated, [1, 3, 2]);
    for v = 1:V
        G{v} = G_tensor(:,:,v);
    end
    %% Update Lagrangian multipliers and penalty parameter
    Phi_tensor = Phi_tensor + mu * (Z_tensor - G_tensor);
    for v = 1:V
        Lambda{v} = Lambda{v} + mu * (X{v} - X{v} * Z{v} - E{v});
        Phi{v} = Phi_tensor(:,:,v);
    end
    %% Update penalty parameter
    mu = min(rho * mu, mu_max);
    %% calculate obj
    temp_1 = 0;
    for v = 1:V
        norms = vecnorm(E{v},2,1);
        temp_1 = temp_1 + sum(loss_c * log(1 + (norms / loss_c)));
    end
    % ||S - sum(omega_v * S^(v))||_F^2
    sumSv = zeros(n,n);
    for v = 1:V
        sumSv = sumSv + omega(v) * S_v{v};
    end
    temp_2 = norm(S-sumSv,'fro')^2;
    
    temp_3 = 0;
    for v = 1:V
        temp_3 = temp_3 + trace(Z{v}'* LS * Z{v});
    end
    obj_iter = temp_1 + lambda1 * temp_2 + lambda2 * temp_3 + lambda3 *calc_tnn(Z_tensor);
    obj = [obj,obj_iter];
    
    if iter>1 && abs(obj(iter-1)-obj(iter))/obj(iter-1) < 1e-6
        break;
    end
end
end

