function Ev = update_Ev(Xv, Zv, Lambdav, mu)
%UPDATE_EV 此处显示有关此函数的摘要
%   此处显示详细说明
[d, n] = size(Xv);
Ev = zeros(d, n);
Mv = Xv - Xv*Zv + Lambdav/mu;  % d x n
% 对每一列进行更新
for i = 1:n
    mi = Mv(:,i);
    b = norm(mi);
    delta = (b + 1)^2 - 4/mu;
    if delta >= 0
        a = (b - 1 + sqrt(delta))/2;
        if a > 0
            AA = (1 - 1/(1 + mu*a + mu*a*a));
            Ev(:,i) = AA * mi;
        else
            Ev(:,i) = 0;
        end
    else
        Ev(:,i) = 0;
    end
end
end

