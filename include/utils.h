#ifndef _UTILS_H_
#define _UTILS_H_

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline void input(const char* msg, const char* fmt, void* address){
    printf("%s ", msg);
    scanf(fmt, address);
}

#endif

