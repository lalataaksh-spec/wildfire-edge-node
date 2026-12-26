#include <stdio.h>
#include <math.h>
#include "../wokwi/model_params.h"
#include "../wokwi/fire_model.h"
#include "../wokwi/test_vectors.h"
int main(){int ok=0;float md=0;for(int i=0;i<N_TEST_VECTORS;i++){float p=fire_infer(TEST_X[i],TEST_BASE[i]);float d=fabsf(p-TEST_P_COLAB[i]);if(d>md)md=d;int pr=p>=FIRE_THRESHOLD;ok+=pr==TEST_Y[i];printf("[REPLAY %02d] label=%d colab=%.6f device=%.6f pred=%d\n",i,TEST_Y[i],TEST_P_COLAB[i],p,pr);}printf("correct %d/%d maxdiff %.2e\n",ok,N_TEST_VECTORS,md);}
