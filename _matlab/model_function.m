function [ TBh, TBv ] = model_function(mv,clayfrac,frequency,locangle,omega,tau,h,Q,Tsk)


E1 = soil_fun_mironov(mv,clayfrac,frequency);
Nrh=2;
Nrv=2;
[rvv,rhh]=reflcoeff(locangle,E1);
rsh=((1-Q)*abs(rhh)^2+Q*abs(rvv)^2)*exp(-h*cos(locangle)^Nrh);  
rsv=((1-Q)*abs(rvv)^2+Q*abs(rhh)^2)*exp(-h*cos(locangle)^Nrv); 

exptauh= exp(-tau);
exptauv=exp(-tau);

Ah=Tsk*(1-exptauh)*(1-omega);
Av=Tsk*(1-exptauv)*(1-omega);

TBv=((1.-rsv).*Tsk*exptauv+Av*(1+rsv*exptauv));
TBh=((1.-rsh).*Tsk*exptauh+Ah*(1+rsh*exptauh));

end