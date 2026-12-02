__attribute__((noinline)) int target_fn(int x){return x*3;}
int main(void){return target_fn(2)!=6;}
