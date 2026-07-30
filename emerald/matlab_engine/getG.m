function G=getG(Vp,Vq,Tx,Tz)
Ax = Vp*Tx';
Az = Vq*Tz';
G = Ax+Az;
end