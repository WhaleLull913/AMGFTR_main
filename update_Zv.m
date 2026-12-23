function Zv = update_Zv(Xv, XtXv, Ev,Gv,LS, Lambdav,Phiv, lambda2, mu)
n = size(XtXv,1);
% Compute A^(v) and B^(v)
A_term = Xv' * (Xv - Ev + Lambdav/mu);
B_term = Gv - Phiv/mu;

% Solve: (2*lambda2/mu * LS + X^T*X + I) * Z = A_term + B_term
term1 = ((2 * lambda2)/mu) * LS + XtXv + eye(n);

Zv = term1 \ (A_term + B_term);

end

