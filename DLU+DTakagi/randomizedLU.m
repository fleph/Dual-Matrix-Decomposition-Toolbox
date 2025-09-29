function [ L, U, P1, P2 ] = randomizedLU( A,l,k,q,mode, gpu, density)
%[ L, U, P1, P2, invL ] = randomizedLU( A,l,k,q,mode, gpu, density) Performs randomized LU Decomposition up to a given rank
%   Input Parameters:
%   A - matrix to be factorized.
%   k - desired rank of the L*U approximation. i.e. rank(L*U).
%   l - number of random projections to use (should be slightly bigger
%   than k)
%   q - number of power iterations to perform (small integer) for
%   improved accuracy on the account of speed. Default is q=0.
%   mode - full or 'econ'. Default is economy.
%   gpu - boolean for indicating whether to run on GPU. If true, A should
%   be already on the GPU.
%
%   Output Parameters:
%   L - Lower trapezoidal matrix
%   U - Upper trapezoidal matrix
%   P1,P2 - permutation matrices, represented as vectors.
%   
%   The approximation error is given by A(P1,P2)-L*U
%
%   If you're using the code, please cite the paper: 
%   G. Shabat, Y. Shmueli, Y. Aizenbud, A. Averbuch, "Randomized LU
%   Decomposition", Applied and Computational Harmonic Analysis, DOI:
%   10.1016/j.acha.2016.04.006, 2016.
%
%   Written by Gil Shabat

if nargin==3
    q=0;
    mode = 'econ';
    gpu = false;
    density=1;
elseif nargin==4
    mode = 'econ';
    gpu = false;
    density=1;
elseif nargin==5
    gpu = false;
    density=1;
elseif nargin==6
    density=1;
end

pinvmode = 'gauss';
if gpu
    pinvmode = 'gpu';
end

[n, m]=size(A);
l = min([l m n]);
if gpu
    Omega = gpuArray.randn(m,l);
    if density<1
        Omega = Omega.*(gpuArray.*rand(m,l)<density)/density;
    end
else
    Omega = randn(m,l);
    if density<1
        Omega = Omega.*(rand(m,l)<density)/density;
    end
        
end


Y= A*Omega;
if q>0
    for ii = 1:q
        Y=A*(A'*Y);
    end
end

[Ly, ~, Py] = lu(Y,'vector');
if l>k
    Ly = Ly(:,1:k);
end% 简单测试脚本 for DLU
rng(1);  % 固定随机数种子便于复现
m = 6; n = 5; k = 3;

% 构造 dual 矩阵
As = randn(m,n);                 % 标准部分
Ai = randn(m,n);                 % dual 部分
A  = cat(3, As, Ai);             % A(:,:,1)=As, A(:,:,2)=Ai

% 调用 DLU 分解
[L,U] = DLU(A,k);

% 验证分解效果
% primal 部分: As ≈ Ls*Us
recon_primal = L(:,:,1)*U(:,:,1);
err_primal   = norm(As - recon_primal,'fro') / norm(As,'fro');

% dual 部分: Ai ≈ Ls*Ui + Li*Us
recon_dual = L(:,:,1)*U(:,:,2) + L(:,:,2)*U(:,:,1);
err_dual   = norm(Ai - recon_dual,'fro') / norm(Ai,'fro');

fprintf('Relative error (primal) = %.2e\n', err_primal);
fprintf('Relative error (dual)   = %.2e\n', err_dual);

invL = Fastpinv(Ly,pinvmode);
B = invL*A(Py,:);
[Lb, Ub, Pb] = LU_Col(B,'regular');
L = Ly*Lb;
U = Ub;
P1=Py;
P2=Pb;
if strcmp(mode,'full')
    L = [L zeros(n,n-k)];
    U = [U; zeros(n-k,m)];
end

end
