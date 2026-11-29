/* Native launcher: same data and update behavior as the original shell launcher. */
#include <mach-o/dyld.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {
    char path[PATH_MAX], resolved[PATH_MAX], resources[PATH_MAX], py[PATH_MAX], app[PATH_MAX], config[PATH_MAX];
    uint32_t len=sizeof(path);
    if (_NSGetExecutablePath(path,&len)!=0 || !realpath(path,resolved)) return 1;
    char *end=strrchr(resolved,'/'); if (!end) return 1; *end=0;
    end=strrchr(resolved,'/'); if (!end) return 1; *end=0;
    if (snprintf(resources,sizeof(resources),"%s/Resources",resolved)>=(int)sizeof(resources) ||
        snprintf(py,sizeof(py),"%s/runtime/bin/python3.12",resources)>=(int)sizeof(py) ||
        snprintf(app,sizeof(app),"%s/app/kcia.py",resources)>=(int)sizeof(app) ||
        snprintf(config,sizeof(config),"%s/app/update-channel.json",resources)>=(int)sizeof(config)) return 1;
    unsetenv("PYTHONHOME"); unsetenv("PYTHONPATH");
    setenv("PYTHONNOUSERSITE","1",1); setenv("PYTHONDONTWRITEBYTECODE","1",1);
    if (access(config,R_OK)==0) setenv("KCIA_UPDATE_CONFIG",config,1);
    const char *home=getenv("HOME"); if (!home || chdir(home)!=0) return 1;
    char **args=calloc((size_t)argc+2,sizeof(char*)); if (!args) return 1;
    args[0]=py; args[1]=app; for(int i=1;i<argc;i++)args[i+1]=argv[i];
    execv(py,args); perror("KCIA launcher"); free(args); return 1;
}
