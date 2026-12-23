// Static component queries only. No MD, optimization or unapproved GPU initialization.
#include "../include/gpu_engine.hpp"

void validate_configuration(const std::map<std::string,std::string>& c){
 require(cfg(c,"experiment")=="hippo_force_components","wrong experiment");
 require(hippoComponents::valid(cfg(c,"component")),"unknown component");
 require(cfg(c,"case")=="H-21k"||cfg(c,"case")=="H-171k"||cfg(c,"case")=="H-1375k-periodic-clone","wrong case");
 require(std::stod(cfg(c,"cutoff_nm"))==.7,"component cutoff differs");
 if(cfg(c,"role")=="ESP"){
  require(cfg(c,"precision")=="mixed"&&cfg(c,"method")=="ESP","ESP precision/method differs");
  require((cfg(c,"reciprocal_q_cut")=="32.0")&&std::stoi(cfg(c,"dispersion_order"))==5,"fixed qcut or S6 order differs");
  int n=std::stoi(cfg(c,"mesh"));require((cfg(c,"case")=="H-21k"&&(n==90||n==96||n==108||n==120)&&cfg(c,"dispersion_mesh")=="42")||((cfg(c,"case")=="H-21k"&&cfg(c,"mesh")=="90"&&cfg(c,"dispersion_mesh")=="42")||(cfg(c,"case")=="H-171k"&&cfg(c,"mesh")=="180"&&cfg(c,"dispersion_mesh")=="84")||(cfg(c,"case")=="H-1375k-periodic-clone"&&cfg(c,"mesh")=="360"&&cfg(c,"dispersion_mesh")=="168")),"ESP grid differs");
 }else{
  const auto role=cfg(c,"role");require(role=="R1"||role=="R2","unknown reference level");
  require(cfg(c,"method")=="PME"&&cfg(c,"precision")=="double","reference backend differs");
  require(std::stoi(cfg(c,"mesh"))==1000&&std::stoi(cfg(c,"dispersion_mesh"))==500,"reference grids differ");
  const bool small=cfg(c,"case")=="H-21k";
  const double tolerance=(role=="R1"?(small?1e-8:3e-7):(small?1e-9:1e-7));
  require(std::stod(cfg(c,"ewald_tolerance"))==tolerance,"reference tolerance differs");
  double a=std::stod(cfg(c,"pme_alpha"));require(a>0&&std::isfinite(a)&&a==std::stod(cfg(c,"dpme_alpha")),"reference alpha differs");
 }
}
std::string mapped_openmm(){
 std::ifstream in("/proc/self/maps");require(bool(in),"cannot inspect actual library mappings");std::string line;std::set<std::string> paths;
 while(std::getline(in,line)){auto at=line.find('/');if(at==std::string::npos)continue;auto path=line.substr(at);if(path.find("libOpenMM")==std::string::npos)continue;paths.insert(fs::canonical(path).string());}
 require(!paths.empty(),"no mapped OpenMM libraries");std::string result="[";bool first=true;
 for(const auto& p:paths){if(!first)result+=",";first=false;result+=quote(p);}return result+"]";
}
int evaluate(const std::map<std::string,std::string>& c,const std::string& profile,const fs::path& out){
 validate_configuration(c);auto data=physical_data(c,false);Engine engine(c,profile,5,cfg(c,"method"));
 std::cerr<<"HIPPO_COMPONENT_LIBRARIES "<<mapped_openmm()<<std::endl;
 require(!fs::exists(out/"component_vectors.bin"),"static component output already exists");fs::create_directories(out);Dataset saved=data;
 std::string energies="[";
 for(size_t j=0;j<data.frames.size();j++){
  gpu_authority();std::cerr<<"HIPPO_COMPONENT_FRAME_STARTED {\"frame\":"<<data.frames[j].index<<"}"<<std::endl;
  auto actual=engine.evaluate(data.frames[j]);saved.frames[j].reference=std::move(actual.vectors);
  if(j){energies+=",";}energies+=json_vector(actual.energy);
  std::cerr<<"HIPPO_COMPONENT_FRAME_COMPLETED {\"frame\":"<<data.frames[j].index<<"}"<<std::endl;
 }
 energies+="]";hippo_measured::write_dataset((out/"component_vectors.bin").string(),saved);
 write_json(out/"result.json","{\"status\":\"component_vectors_measured\",\"case\":"+quote(cfg(c,"case"))+",\"role\":"+quote(cfg(c,"role"))+",\"component\":"+quote(cfg(c,"component"))+",\"precision\":"+quote(cfg(c,"precision"))+",\"frames\":5,\"integrated_steps\":0,\"energy_kJ_mol\":"+energies+",\"raw_slots\":[\"component_force_allgroups\",\"component_force_HIPPOgroup\",\"induced_dipoles\"]}");return 0;
}
int check_profile(const std::map<std::string,std::string>&c,const std::string&profile,int P,bool heldout,const fs::path&out,const std::string&method="ESP",const fs::path&raw={}){
 gpu_authority(heldout);auto data=physical_data(c,heldout);Engine engine(c,profile,P,method);std::cerr<<"HIPPO_COMPONENT_LIBRARIES "<<mapped_openmm()<<std::endl;
 const auto vectors=raw.empty()?out/"vectors.bin":raw;fs::create_directories(vectors.parent_path());
 auto result=measure_all(engine,data,vectors);
 write_json(out/"result.json","{\"case\":"+quote(cfg(c,"case"))+",\"method\":"+quote(method)+",\"phase\":"+quote(heldout?"heldout":"calibration")+",\"profile\":"+quote(profile)+",\"measurement\":"+measurement_json(result)+"}");
 return 0;
}
int nve(const std::map<std::string,std::string>&c,const std::string&profile,int P,const std::string&method,const fs::path&out){
 gpu_authority();fs::create_directories(out);Engine e(c,profile,P,method,false);std::cerr<<"HIPPO_COMPONENT_LIBRARIES "<<mapped_openmm()<<std::endl;
 e.context->setState(*e.state);e.context->applyConstraints(1e-8);e.context->applyVelocityConstraints(1e-8);e.context->setTime(0);e.context->setStepCount(0);
 std::ofstream csv(out/"energy.csv");csv<<std::setprecision(17)<<"time_ps,potential_kJ_mol,kinetic_kJ_mol,total_kJ_mol\n";
 const int steps=100000,interval=100;long double sx=0,sy=0,sxx=0,sxy=0;int count=0;double initial=0,emin=0,emax=0,max_constraint=0;
 auto started=Clock::now();
 for(int step=0;step<=steps;step+=interval){
  gpu_authority();auto state=e.context->getState(OpenMM::State::Energy|(step==0||step==steps?OpenMM::State::Positions:0));
  const double time=state.getTime(),u=state.getPotentialEnergy(),k=state.getKineticEnergy(),energy=u+k;
  require(std::isfinite(time)&&std::isfinite(u)&&std::isfinite(k),"nonfinite NVE energy");
  if(step==0)initial=emin=emax=energy;
  emin=std::min(emin,energy);emax=std::max(emax,energy);
  csv<<time<<','<<u<<','<<k<<','<<energy<<'\n';const long double y=energy-initial;sx+=time;sy+=y;sxx+=time*time;sxy+=time*y;count++;
  if(step==0||step==steps){
   const auto&pos=state.getPositions();
   for(int j=0;j<e.system->getNumConstraints();j++){int a,b;double distance;e.system->getConstraintParameters(j,a,b,distance);auto dr=pos[a]-pos[b];OpenMM::Vec3 box[3];state.getPeriodicBoxVectors(box[0],box[1],box[2]);
             for(int k=0;k<3;k++)dr[k]-=box[k][k]*std::nearbyint(dr[k]/box[k][k]);
             double length=std::sqrt(dr.dot(dr));max_constraint=std::max(max_constraint,std::abs(length-distance)/distance);}
   require(max_constraint<=1e-6,"NVE position constraint residual exceeded fixed tolerance");
  }
  if(step%10000==0)std::cerr<<"HIPPO_NVE_PROGRESS "<<step<<std::endl;
  if(step<steps)e.integrator->step(interval);
 }
 csv.close();require(bool(csv)&&e.context->getStepCount()==steps,"NVE data/step count differs");
 const double slope=double((count*sxy-sx*sy)/(count*sxx-sx*sx));
 write_json(out/"result.json","{\"status\":\"complete\",\"case\":"+quote(cfg(c,"case"))+",\"method\":"+quote(method)+",\"profile\":"+quote(profile)+",\"steps\":100000,\"duration_ps\":100,\"dt_fs\":1,\"repeats\":1,\"constraint_tolerance\":1e-8,\"initial_projection\":true,\"maximum_relative_position_constraint_residual\":"+number(max_constraint)+",\"energy_slope_kJ_mol_ps\":"+number(slope)+",\"energy_slope_per_atom_kJ_mol_ps\":"+number(slope/e.system->getNumParticles())+",\"energy_range_kJ_mol\":"+number(emax-emin)+",\"wall_seconds\":"+number(std::chrono::duration<double>(Clock::now()-started).count())+"}");
 return 0;
}
int checkDirectionalEnergy(const std::map<std::string,std::string>& c,const std::string& profile,
                           const fs::path& out) {
    gpu_authority(true);
    const auto data=physical_data(c,true);
    Engine engine(c,profile,5,"ESP");
    std::cerr<<"HIPPO_COMPONENT_LIBRARIES "<<mapped_openmm()<<std::endl;
    constexpr double h=.0007;
    const std::array<int,6> offsets{{-4,-2,-1,1,2,4}};
    std::string records="[";
    for(const auto& frame:data.frames){
        const auto observed=engine.evaluate(frame);
        const auto& reference=frame.reference[0];
        require(reference.size()==observed.vectors[0].size() && reference.size()==frame.positions.size(),
                "directional sample array shape differs");
        double scale=0;
        for(double component:reference)scale=std::max(scale,std::abs(component));
        require(scale>0&&std::isfinite(scale),"invalid archived force direction");
        long double projected=0;
        std::vector<OpenMM::Vec3> positions(reference.size()/3),direction(positions.size());
        for(std::size_t i=0;i<positions.size();i++)for(int k=0;k<3;k++){
            direction[i][k]=reference[3*i+k]/scale;
            projected-=observed.vectors[0][3*i+k]*direction[i][k];
        }
        std::array<double,6> u{};
        for(std::size_t j=0;j<offsets.size();j++){
            gpu_authority(true);
            for(std::size_t i=0;i<positions.size();i++)for(int k=0;k<3;k++)
                positions[i][k]=frame.positions[3*i+k]+h*offsets[j]*direction[i][k];
            engine.context->setPositions(positions);
            u[j]=engine.context->getState(OpenMM::State::Energy).getPotentialEnergy();
            require(std::isfinite(u[j]),"nonfinite directional potential energy");
        }
        require(std::isfinite(projected)&&std::abs(projected)>1&&engine.context->getStepCount()==0,
                "invalid directional force or unexpected integration");
        if(records.size()>1)records+=",";
        records+="{\"frame\":"+std::to_string(frame.index)+",\"work_gradient_kJ_mol_nm\":"+
                 number(projected)+",\"potential_kJ_mol\":"+json_vector(u)+"}";
    }
    write_json(out/"directional.json","{\"step_nm\":"+number(h)+",\"offsets\":"+json_vector(offsets)+
               ",\"frames\":"+records+"]}");
    return 0;
}

int main(int argc,char** argv){try{
 std::locale::global(std::locale::classic());require(argc>=2,"mode required");std::string mode=argv[1];
 if(mode=="inspect-mask"){
  require(argc==4,"inspect-mask system component");std::ifstream input(argv[2]);require(bool(input),"missing System XML");
  std::unique_ptr<OpenMM::System> system(OpenMM::XmlSerializer::deserialize<OpenMM::System>(input));
  require(system->getNumForces()==1,"component System must contain exactly one HIPPO force");
  auto* force=dynamic_cast<OpenMM::HippoNonbondedForce*>(&system->getForce(0));require(force!=nullptr,"HIPPO force missing");
  std::cout<<hippoComponents::mask(*force,argv[3])<<'\n';return 0;
 }
 if(mode=="inspect-config"){
  require(argc==3,"inspect-config config");validate_configuration(read_config(argv[2]));std::cout<<"{\"configuration_valid\":true,\"Context_created\":false}\n";return 0;
 }
 require(mode=="guard"||mode=="heldout"||mode=="timing"||mode=="nve"||mode=="directional","unsupported static-only component mode");gpu_authority();if(mode=="guard"){require(argc==2,"guard arguments differ");return 0;}
 if(mode=="timing"||mode=="heldout"||mode=="nve"||mode=="directional"){
  require(argc==5,"near test config profile output");
  auto c=read_config(argv[2]);validate_configuration(c);
  require(cfg(c,"role")=="ESP"&&cfg(c,"component")=="full"&&cfg(c,"precision")=="mixed"&&
          cfg(c,"ewald_tolerance")=="1e-5"&&((cfg(c,"case")=="H-21k"&&cfg(c,"mesh")=="90"&&cfg(c,"dispersion_mesh")=="42")||(cfg(c,"case")=="H-171k"&&cfg(c,"mesh")=="180"&&cfg(c,"dispersion_mesh")=="84")||(cfg(c,"case")=="H-1375k-periodic-clone"&&cfg(c,"mesh")=="360"&&cfg(c,"dispersion_mesh")=="168")),
          "refit timing requires the fixed complete H-21k System");
  require(((cfg(c,"case")=="H-21k"&&cfg(c,"mesh")=="90"&&cfg(c,"dispersion_mesh")=="42")||(cfg(c,"case")=="H-171k"&&cfg(c,"mesh")=="180"&&cfg(c,"dispersion_mesh")=="84")||(cfg(c,"case")=="H-1375k-periodic-clone"&&cfg(c,"mesh")=="360"&&cfg(c,"dispersion_mesh")=="168"))&&
          cfg(c,"certified_profile")==argv[3],"H-21k Coulomb table test identity differs");
  if(mode=="directional")return checkDirectionalEnergy(c,argv[3],argv[4]);
  if(mode=="heldout"){
    gpu_authority(true);
    return check_profile(c,argv[3],5,true,argv[4]);
  }
  if(mode=="nve"){
    require(cfg(c,"near_evaluator")=="c5-hermite","short NVE is for the table evaluator");
    return nve(c,argv[3],5,"ESP",argv[4]);
  }
  return timing(c,argv[3],"ESP",5,argv[4]);
 }
 return 2;
}catch(const std::exception& e){std::cerr<<"HIPPO_COMPONENT_FATAL "<<e.what()<<'\n';return 1;}}
